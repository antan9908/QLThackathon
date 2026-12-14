"""Qiskit-backed API for GHZ circuit generation and simulation."""

from __future__ import annotations

import os
import re
import threading
import time
import hashlib
from collections import OrderedDict
from math import ceil
from typing import Any, Literal

import requests
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Pauli, Statevector, partial_trace
from qiskit import qasm3
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

app = FastAPI(title="Qubit Research Circuit API", version="0.1.0")


class ExperimentRequest(BaseModel):
    prompt: str = Field(
        default="Create a 3-qubit GHZ state optimized for linear hardware connectivity",
        min_length=1,
        max_length=2000,
    )
    shots: int = Field(default=2048, ge=1, le=1_000_000)
    noise_probability: float = Field(default=0.01, ge=0.0, le=0.5)
    topology: Literal["linear"] = "linear"
    seed: int = Field(default=17, ge=0)


class GateOperation(BaseModel):
    gate: Literal["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz", "cp", "swap", "ccx", "mcx", "mcp"]
    qubits: list[int]
    angle: float | None = None


class CircuitPlan(BaseModel):
    title: str
    explanation: str
    num_qubits: int = Field(ge=1, le=8)
    operations: list[GateOperation] = Field(max_length=256)
    refined_operations: list[GateOperation] = Field(default_factory=list, max_length=256)
    assumptions: list[str] = Field(default_factory=list, max_length=12)
    output_qubits: list[int] = Field(default_factory=list, max_length=8)
    output_label: str | None = Field(default=None, max_length=80)


class PlannerError(ValueError):
    """A user-facing error from circuit planning."""


class _GeminiRateLimiter:
    """Limit local Gemini request frequency and honor provider cooldowns."""

    def __init__(self, min_interval_seconds: float = 5.0) -> None:
        self._min_interval = min_interval_seconds
        self._lock = threading.Lock()
        self._next_request_at = 0.0
        self._blocked_until = 0.0
        self._in_flight = False

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(self._next_request_at, self._blocked_until) - now
            if self._in_flight:
                wait = max(wait, 2.0)
            if wait > 0:
                raise PlannerError(f"Gemini is rate-limited locally. Retry in {ceil(wait)} seconds.")
            self._next_request_at = now + self._min_interval
            self._in_flight = True

    def release(self) -> None:
        with self._lock:
            self._in_flight = False

    def cooldown(self, seconds: float) -> None:
        with self._lock:
            self._blocked_until = max(self._blocked_until, time.monotonic() + max(1.0, seconds))


_GEMINI_RATE_LIMITER = _GeminiRateLimiter()

# Successful logical plans are independent of shots, noise and random seed.
_PLAN_CACHE: OrderedDict[tuple[str, str, str, str], dict[str, Any]] = OrderedDict()
_PLAN_CACHE_LOCK = threading.Lock()
_PLAN_CACHE_LIMIT = 128


def _angle_value(text: str) -> float | None:
    value = text.strip().lower().replace("π", "pi").replace(" ", "")
    value = re.sub(r"^pi/(\d+(?:\.\d+)?)$", r"pi/\1", value)
    if value == "pi":
        return float(np.pi)
    match = re.fullmatch(r"pi/(\d+(?:\.\d+)?)", value)
    if match:
        return float(np.pi) / float(match.group(1))
    try:
        return float(value)
    except ValueError:
        return None


def _explicit_prompt_requirements(prompt: str) -> list[dict[str, Any]]:
    """Extract unambiguous gate instructions; vague algorithm goals remain model-led."""
    text = prompt.lower().replace("π", "pi").replace("→", " to ")
    found: list[tuple[int, dict[str, Any]]] = []
    angle_pattern = r"\b(r[xyz]|cp)\s*\(\s*([^)]*?)\s*\)\s*(?:(?:on|to)\s+)?q(\d+)(?:\s*(?:and|,|to|between)\s*q?(\d+))?"
    for match in re.finditer(angle_pattern, text):
        gate, raw_angle, first, second = match.groups()
        angle = _angle_value(raw_angle)
        if angle is not None:
            found.append((match.start(), {"gate": gate, "qubits": [int(first)] + ([int(second)] if second else []), "angle": angle}))
    # Controlled operations, including natural language control/target phrasing.
    controlled = r"\b(cnot|cx|cz|swap)\b\s*(?:from\s+)?q(\d+)\s*(?:to|and|with|between)\s*q?(\d+)"
    for match in re.finditer(controlled, text):
        gate, first, second = match.groups()
        found.append((match.start(), {"gate": {"cnot": "cx"}.get(gate, gate), "qubits": [int(first), int(second)]}))
    # Explicit single-qubit named gates, allowing H to q2 and q3 / H on q2.
    single = r"\b(h|x|y|z|s|t)\b(?:\s+gate)?\s+(?:on|to|apply(?:\s+to)?)\s+q(\d+)(?:\s*(?:and|,|&)\s*q?(\d+))?"
    for match in re.finditer(single, text):
        gate, first, second = match.groups()
        found.append((match.start(), {"gate": gate, "qubits": [int(first)]}))
        if second:
            found.append((match.start() + 0.0001, {"gate": gate, "qubits": [int(second)]}))
    phase_pattern = r"\bcontrolled[- ]phase\s+(?:gate\s+)?(?:of\s+)?(pi(?:/\d+(?:\.\d+)?)?|\d+(?:\.\d+)?)\s+between\s+(?:q(\d+)\s+and\s+q?(\d+)|them)"
    for match in re.finditer(phase_pattern, text):
        angle = _angle_value(match.group(1))
        if angle is None:
            continue
        if match.group(2) and match.group(3):
            qubits = [int(match.group(2)), int(match.group(3))]
        else:
            prior_pair = next((
                [int(item.group(2)), int(item.group(3))]
                for item in reversed(list(re.finditer(single, text[:match.start()])))
                if item.group(1) == "h" and item.group(3)
            ), None)
            if not prior_pair:
                continue
            qubits = prior_pair
        found.append((match.start(), {"gate": "cp", "qubits": qubits, "angle": angle}))
    found.sort(key=lambda item: item[0])
    # Deduplicate overlaps while preserving the order stated by the user.
    result: list[dict[str, Any]] = []
    for _, requirement in found:
        if not result or requirement != result[-1]:
            result.append(requirement)
    return result


def _check_prompt_consistency(prompt: str, plan: CircuitPlan) -> None:
    requirements = _explicit_prompt_requirements(prompt)
    if not requirements:
        return
    planned = [operation.model_dump(exclude_none=True) for operation in plan.operations]
    cursor = 0
    for required in requirements:
        matched = False
        while cursor < len(planned):
            operation = planned[cursor]
            cursor += 1
            if operation["gate"] != required["gate"] or operation["qubits"] != required["qubits"]:
                continue
            if "angle" in required and abs(operation.get("angle", 1e9) - required["angle"]) > 1e-4:
                continue
            matched = True
            break
        if not matched:
            raise PlannerError(f"Plan does not preserve an explicitly requested {required['gate'].upper()} operation on {required['qubits']} in the requested order.")


def _plan_cache_key(prompt: str, local_model: str, api_model: str, api_key: str) -> tuple[str, str, str, str]:
    return (" ".join(prompt.split()).casefold(), local_model, api_model, hashlib.sha256(api_key.encode()).hexdigest() if api_key else "")


def _gemini_retry_after(response: requests.Response, detail: str) -> float:
    """Read a retry delay from the response, with a conservative default."""
    header = response.headers.get("Retry-After", "")
    try:
        return max(1.0, float(header))
    except (TypeError, ValueError):
        match = re.search(r"retry(?: in)?\s+(\d+(?:\.\d+)?)\s*s", detail, re.IGNORECASE)
        return max(1.0, float(match.group(1))) if match else 60.0


_GEMINI_PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING", "description": "Short title for the circuit artifact."},
        "explanation": {"type": "STRING", "description": "Explain the planned circuit and its gate sequence."},
        "num_qubits": {"type": "INTEGER", "description": "Number of qubits, from 1 through 8."},
        "operations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "gate": {"type": "STRING", "enum": ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz", "cp", "swap", "ccx", "mcx", "mcp"]},
                    "qubits": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "angle": {"type": "NUMBER", "description": "Radians; required for RX, RY, RZ, CP, and MCP."},
                },
                "required": ["gate", "qubits"],
                "propertyOrdering": ["gate", "qubits", "angle"],
            },
        },
        "refined_operations": {
            "type": "ARRAY",
            "description": "An exactly equivalent unitary circuit with fewer routing or entangling gates when possible. If unsure, repeat operations unchanged.",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "gate": {"type": "STRING", "enum": ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz", "cp", "swap", "ccx", "mcx", "mcp"]},
                    "qubits": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "angle": {"type": "NUMBER"},
                },
                "required": ["gate", "qubits"],
                "propertyOrdering": ["gate", "qubits", "angle"],
            },
        },
        "assumptions": {"type": "ARRAY", "items": {"type": "STRING"}},
        "output_qubits": {"type": "ARRAY", "items": {"type": "INTEGER"}, "description": "Qubits that encode the requested answer, ordered from leftmost output bit to rightmost."},
        "output_label": {"type": "STRING", "description": "Short label for the selected output register, e.g. measured secret or receiver."},
    },
    "required": ["title", "explanation", "num_qubits", "operations", "refined_operations", "assumptions"],
    "propertyOrdering": ["title", "explanation", "num_qubits", "operations", "refined_operations", "assumptions"],
}


def _plan_with_gemini(prompt: str, api_key: str, model: str) -> CircuitPlan:
    instructions = """You are a quantum-circuit compiler. Translate the user's natural-language task into a correct logical circuit, including standard algorithms, arithmetic, state preparation, and output decoding. Plan the algorithm first, then emit its gates; do not substitute a similarly named but different circuit. Use zero-based Qiskit qubit indices, with printed bitstrings in q[n-1]...q[0] order. Measurements are added by the simulator.

Use H/X/Y/Z/S/T, RX/RY/RZ, CX/CZ/CP, SWAP, CCX (Toffoli), MCX, and MCP. For CCX/MCX/MCP, list controls first and target last; MCP also requires its angle in radians. Circuit routing and decomposition of multi-controlled gates are done by Qiskit after planning. Keep the circuit within 8 qubits and 256 operations.

For iterative algorithms, preserve the requested iteration count. Grover: apply H to all search qubits; implement the oracle by X-conjugating zero positions of the marked string around one MCP(π) across all search qubits; implement each diffuser as H-all, X-all, MCP(π), X-all, H-all. The target string is written q[n-1]...q[0]. Use the MCP macro gate; Qiskit decomposes it. Bernstein-Vazirani uses one phase-kickback ancilla and an answer register of input qubits. Phase estimation uses controlled powers of the unitary, inverse QFT, and the counting register as output. Teleportation includes Bell-pair preparation, Bell-basis operations, and receiver corrections. Arithmetic uses reversible XOR and Toffoli logic. A single-qubit probability p is prepared by RY(2 asin(sqrt(p))). For requested state vectors, preserve amplitudes and relative phases.

Set output_qubits to the answer register only when ancillary/work qubits should not be included in the reported answer; order them leftmost output bit first (the same order as the displayed bitstring). Set output_label to a concise label. Otherwise leave output_qubits empty. Populate assumptions where conventions are ambiguous.

Return a logical circuit first without hardware-routing SWAPs. Propose refined_operations only if you can guarantee exactly the same unitary for every input state; otherwise copy operations unchanged. Never remove requested operations or change semantics. Return only schema-valid JSON, no code or markdown."""
    payload = {
        "systemInstruction": {"parts": [{"text": instructions}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
                    "temperature": 0.1,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "responseSchema": _GEMINI_PLAN_SCHEMA,
        },
    }
    _GEMINI_RATE_LIMITER.acquire()
    try:
        try:
            gemini_timeout = max(5.0, float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "20")))
        except ValueError:
            gemini_timeout = 20.0
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=gemini_timeout,
        )
    except requests.RequestException as exc:
        raise PlannerError("Could not reach Gemini. Check the internet connection and retry.") from exc
    finally:
        _GEMINI_RATE_LIMITER.release()

    if response.status_code >= 400:
        try:
            detail = response.json().get("error", {}).get("message", "")
        except ValueError:
            detail = ""
        if response.status_code in (401, 403):
            raise PlannerError("Gemini rejected the API key. Check that the key is active and has Gemini API access.")
        if response.status_code == 429:
            retry_after = _gemini_retry_after(response, detail)
            _GEMINI_RATE_LIMITER.cooldown(retry_after)
            raise PlannerError(f"Gemini rate limit reached. Retry in about {ceil(retry_after)} seconds.")
        message = f"Gemini request failed ({response.status_code})."
        if detail:
            message += f" {detail}"
        raise PlannerError(message)

    try:
        body = response.json()
        candidates = body.get("candidates", [])
        if not candidates:
            reason = body.get("promptFeedback", {}).get("blockReason")
            if reason:
                raise PlannerError(f"Gemini blocked the request ({reason}). Rephrase the circuit prompt.")
            raise PlannerError("Gemini returned no circuit plan. Retry the request.")
        candidate = candidates[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = next((part["text"] for part in parts if "text" in part), None)
        if not text:
            finish = candidate.get("finishReason", "unknown")
            raise PlannerError(f"Gemini returned no plan text (finish reason: {finish}). Retry the request.")
        plan = CircuitPlan.model_validate_json(text)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}"
            for issue in exc.errors(include_input=False)[:4]
        )
        raise PlannerError(f"Gemini returned a plan with invalid fields: {problems}") from exc
    except PlannerError:
        raise
    except (KeyError, IndexError, StopIteration, TypeError, ValueError) as exc:
        raise PlannerError(f"Gemini's response was not valid circuit-plan JSON: {exc}") from exc
    if not plan.operations:
        raise PlannerError("Gemini did not produce any gates. Add a circuit objective, such as a target state or algorithm.")
    return plan


def _plan_with_ollama(prompt: str, model: str, base_url: str | None = None) -> CircuitPlan:
    """Plan locally through Ollama, returning only a validated circuit plan."""
    endpoint = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
    try:
        local_timeout = max(1.0, float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "20")))
    except ValueError:
        local_timeout = 20.0
    instructions = """You are a quantum-circuit compiler. Translate natural-language tasks into correct circuits for algorithms, reversible arithmetic, and state preparation. Plan the algorithm first, then emit gates; do not replace it with a merely similar circuit. Use zero-based Qiskit qubits and bitstrings ordered q[n-1]...q[0]. The simulator measures all qubits automatically.

Supported gates: h,x,y,z,s,t,rx,ry,rz,cx,cz,cp,swap,ccx,mcx,mcp. For ccx/mcx/mcp, list controls first and target last; mcp also needs an angle in radians. Qiskit handles routing and decomposes multi-controlled gates. Use at most 8 qubits and 256 operations. Respect exact iteration counts. Grover: H all search qubits; oracle by X-conjugating zero positions of the marked string around one MCP(π) across the search register; each diffuser is H-all, X-all, MCP(π), X-all, H-all. Interpret the target left-to-right as q[n-1]...q[0], and emit MCP as one macro gate rather than decomposing it. Bernstein-Vazirani uses one phase-kickback ancilla and returns the input register. Phase estimation uses controlled powers and inverse QFT, returning the counting register. Teleportation needs Bell preparation, Bell-basis operations and receiver corrections. Arithmetic uses reversible XOR/Toffoli. A single-qubit probability p is prepared by RY(2 asin(sqrt(p))). Preserve requested state-vector amplitudes and relative phases.

Set output_qubits to the answer register, leftmost bit first, when ancillas/work qubits should be omitted from the reported answer. Set output_label to a short description. Otherwise use an empty output_qubits list. Include assumptions for ambiguous conventions. Return JSON only with this shape: {"title":"...","explanation":"...","num_qubits":2,"operations":[{"gate":"h","qubits":[0]}],"refined_operations":[],"assumptions":[],"output_qubits":[],"output_label":""}. For RX/RY/RZ/CP/MCP include numeric radians. CX/CCX controls precede targets. Do not include measurements. For refined_operations, copy operations unchanged unless you can guarantee unitary equivalence. Do not add routing SWAPs."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.05, "num_predict": 768, "num_ctx": 4096},
    }
    messages = payload["messages"]
    last_error: Exception | None = None
    deadline = time.monotonic() + local_timeout
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PlannerError(f"Local planning exceeded its {local_timeout:g}-second time limit; switching to Gemini fallback.")
        content = ""
        try:
            response = requests.post(f"{endpoint}/api/chat", json=payload, timeout=(min(3.0, remaining), remaining))
            response.raise_for_status()
            body = response.json()
            content = body["message"]["content"]
            plan = CircuitPlan.model_validate_json(content)
            if not plan.refined_operations:
                plan.refined_operations = list(plan.operations)
            _validate_plan_operations(plan)
            _check_prompt_consistency(prompt, plan)
            return plan
        except requests.RequestException as exc:
            if isinstance(exc, requests.Timeout):
                raise PlannerError(f"Local planning exceeded its {local_timeout:g}-second time limit; switching to Gemini fallback.") from exc
            raise PlannerError(f"Ollama is unavailable: {exc}") from exc
        except (KeyError, TypeError, ValueError, ValidationError, PlannerError) as exc:
            last_error = exc
            if attempt:
                break
            # Ask the local model to repair its own structured plan before falling back.
            messages.extend([
                {"role": "assistant", "content": content if "content" in locals() else ""},
                {"role": "user", "content": (
                    "The previous plan did not pass validation: " + str(exc) +
                    ". Re-read my original request, fix every issue, and return the complete corrected JSON plan only. "
                    "Preserve the requested gates, qubits, order, and numeric radians."
                )},
            ])
    raise PlannerError(f"The local model could not produce a valid circuit plan after one repair attempt: {last_error}") from last_error


def _noise_model(probability: float) -> NoiseModel:
    model = NoiseModel()
    if probability:
        model.add_all_qubit_quantum_error(
            depolarizing_error(probability, 1), ["h", "u", "x", "sx"]
        )
        model.add_all_qubit_quantum_error(
            depolarizing_error(min(probability * 1.5, 0.9), 2), ["cx", "swap"]
        )
        p = min(probability * 0.75, 0.49)
        model.add_all_qubit_readout_error(ReadoutError([[1-p, p], [p, 1-p]]))
    return model


def _route(circuit: QuantumCircuit, optimize: bool) -> QuantumCircuit:
    coupling_edges = [edge for wire in range(circuit.num_qubits - 1) for edge in ((wire, wire + 1), (wire + 1, wire))]
    if circuit.num_qubits == 1:
        return transpile(
            circuit,
            basis_gates=["u", "cx", "swap"],
            optimization_level=3 if optimize else 0,
            seed_transpiler=11,
        )
    linear_coupling = CouplingMap(couplinglist=coupling_edges)
    return transpile(
        circuit,
        basis_gates=["u", "cx", "swap"],
        coupling_map=linear_coupling,
        initial_layout=list(range(circuit.num_qubits)),
        optimization_level=3 if optimize else 0,
        seed_transpiler=11,
    )


def _bloch_vectors(circuit: QuantumCircuit) -> list[dict[str, Any]]:
    state = Statevector.from_instruction(circuit)
    vectors = []
    for qubit in range(circuit.num_qubits):
        traced_out = [other for other in range(circuit.num_qubits) if other != qubit]
        reduced_state = partial_trace(state, traced_out)
        vector = [
            float(np.real(np.trace(reduced_state.data @ Pauli(axis).to_matrix())))
            for axis in ("X", "Y", "Z")
        ]
        vectors.append({"qubit": qubit, "x": vector[0], "y": vector[1], "z": vector[2]})
    return vectors


def _summary(circuit: QuantumCircuit, *, bloch_circuit: QuantumCircuit | None = None) -> dict[str, Any]:
    counts = {str(gate): int(count) for gate, count in circuit.count_ops().items()}
    swaps, cxs = counts.get("swap", 0), counts.get("cx", 0)
    gate_sequence = []
    for item in circuit.data:
        gate = item.operation
        if gate.name == "barrier":
            continue
        gate_sequence.append({
            "gate": gate.name,
            "qubits": [circuit.find_bit(qubit).index for qubit in item.qubits],
            "params": [float(param) for param in gate.params if isinstance(param, (int, float, np.number))],
        })
    return {
        "name": circuit.name,
        "qubits": circuit.num_qubits,
        "depth": int(circuit.depth() or 0),
        "gate_counts": counts,
        "swap_count": swaps,
        "cnot_equivalent_count": cxs + 3 * swaps + 2 * counts.get("cp", 0),
        "circuit_text": str(circuit.draw(output="text", fold=-1)),
        "gate_sequence": gate_sequence,
        "openqasm3": qasm3.dumps(circuit),
        "qiskit_python": _qiskit_python(circuit),
        "bloch_vectors": _bloch_vectors(bloch_circuit if bloch_circuit is not None else circuit),
    }


def _qiskit_python(circuit: QuantumCircuit) -> str:
    """Return a standalone Python script that reconstructs a circuit."""
    lines = ["from qiskit import QuantumCircuit", "", f"qc = QuantumCircuit({circuit.num_qubits})"]
    for item in circuit.data:
        operation = item.operation
        name = operation.name
        qubits = [circuit.find_bit(qubit).index for qubit in item.qubits]
        if name in {"rx", "ry", "rz"}:
            angle = float(operation.params[0])
            lines.append(f"qc.{name}({angle!r}, {qubits[0]})")
        elif name in {"u", "u3"}:
            angles = ", ".join(repr(float(value)) for value in operation.params)
            lines.append(f"qc.u({angles}, {qubits[0]})")
        elif name in {"h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "id"}:
            lines.append(f"qc.{name}({qubits[0]})")
        elif name == "cp":
            lines.append(f"qc.cp({float(operation.params[0])!r}, {qubits[0]}, {qubits[1]})")
        elif name in {"cx", "cz", "swap"}:
            lines.append(f"qc.{name}({qubits[0]}, {qubits[1]})")
        elif name == "ccx":
            lines.append(f"qc.ccx({qubits[0]}, {qubits[1]}, {qubits[2]})")
        elif name != "barrier":
            raise ValueError(f"Python export does not support the {name!r} instruction yet.")
    lines.extend(["", "print(qc.draw(output='text'))"])
    return "\n".join(lines) + "\n"


def build_circuit(num_qubits: int, operations: list[dict[str, Any]]) -> QuantumCircuit:
    """Build a small editable circuit from validated gate and wire selections."""
    if not 1 <= num_qubits <= 8:
        raise ValueError("Choose between 1 and 8 qubits.")
    if len(operations) > 256:
        raise ValueError("A circuit can contain at most 256 gates in this prototype.")
    circuit = QuantumCircuit(num_qubits, name="custom_circuit")
    for item in operations:
        gate = str(item.get("gate", "")).lower()
        wires = [int(wire) for wire in item.get("qubits", [])]
        if any(wire < 0 or wire >= num_qubits for wire in wires):
            raise ValueError("A gate refers to a qubit outside the current circuit.")
        if gate in {"h", "x", "y", "z", "s", "t"} and len(wires) == 1:
            getattr(circuit, gate)(wires[0])
        elif gate in {"rx", "ry", "rz"} and len(wires) == 1:
            angle = float(item.get("angle", 0.0))
            if not -6.28319 <= angle <= 6.28319:
                raise ValueError("Rotation angle must be between -2π and 2π radians.")
            getattr(circuit, gate)(angle, wires[0])
        elif gate == "cp" and len(wires) == 2 and wires[0] != wires[1]:
            angle = item.get("angle")
            if angle is None or not -6.28319 <= float(angle) <= 6.28319:
                raise ValueError("CP needs an angle between -2π and 2π radians.")
            circuit.cp(float(angle), wires[0], wires[1])
        elif gate in {"cx", "cz", "swap"} and len(wires) == 2 and wires[0] != wires[1]:
            getattr(circuit, gate)(wires[0], wires[1])
        elif gate == "ccx" and len(wires) == 3 and len(set(wires)) == 3:
            circuit.ccx(*wires)
        elif gate == "mcx" and len(wires) >= 3 and len(set(wires)) == len(wires):
            circuit.mcx(wires[:-1], wires[-1])
        elif gate == "mcp" and len(wires) >= 3 and len(set(wires)) == len(wires):
            angle = item.get("angle")
            if angle is None:
                raise ValueError("MCP needs an angle in radians.")
            circuit.mcp(float(angle), wires[:-1], wires[-1])
        else:
            raise ValueError(f"Invalid qubits or unsupported gate: {gate!r}.")
    return circuit


def simulate_circuit(
    circuit: QuantumCircuit, shots: int, noise_probability: float, seed: int = 17
) -> dict[str, Any]:
    simulator_circuit = transpile(
        circuit, basis_gates=["u", "cx", "swap"], optimization_level=0
    )
    ideal = _counts(simulator_circuit, shots, NoiseModel(), seed)
    noisy = _counts(simulator_circuit, shots, _noise_model(noise_probability), seed)
    return {
        "circuit": _summary(circuit),
        "shots": shots,
        "noise_probability": noise_probability,
        "ideal_counts": ideal,
        "noisy_counts": noisy,
    }


def _counts(circuit: QuantumCircuit, shots: int, noise: NoiseModel, seed: int) -> dict[str, int]:
    measured = circuit.copy()
    measured.measure_all()
    result = AerSimulator(noise_model=noise).run(
        measured, shots=shots, seed_simulator=seed
    ).result()
    raw_counts = {str(bits): int(count) for bits, count in result.get_counts().items()}
    # Routing can permute logical wires onto physical wires. Restore logical
    # q[n-1]...q[0] order so displayed answers agree with the prompt.
    layout = getattr(circuit, "layout", None)
    if layout is None:
        return raw_counts
    final_physical_for_logical = layout.final_index_layout()
    if len(final_physical_for_logical) != circuit.num_qubits:
        return raw_counts
    corrected: dict[str, int] = {}
    for raw_bits, count in raw_counts.items():
        bits = raw_bits.replace(" ", "")
        logical_bits = "".join(
            bits[circuit.num_qubits - 1 - final_physical_for_logical[qubit]]
            for qubit in reversed(range(circuit.num_qubits))
        )
        corrected[logical_bits] = corrected.get(logical_bits, 0) + count
    return corrected


def _project_counts(counts: dict[str, int], num_qubits: int, output_qubits: list[int]) -> dict[str, int]:
    """Marginalize ancillary wires into the requested logical output register."""
    if not output_qubits:
        return counts
    projected: dict[str, int] = {}
    for raw_bits, count in counts.items():
        bits = raw_bits.replace(" ", "")
        answer = "".join(bits[num_qubits - 1 - qubit] for qubit in output_qubits)
        projected[answer] = projected.get(answer, 0) + count
    return dict(sorted(projected.items()))


def _validate_plan_operations(plan: CircuitPlan) -> None:
    """Reject plans that parse as JSON but cannot be built as Qiskit circuits."""
    if not plan.operations:
        raise PlannerError("Planner returned an empty circuit.")
    operations = [operation.model_dump(exclude_none=True) for operation in plan.operations]
    refined_operations = [operation.model_dump(exclude_none=True) for operation in plan.refined_operations]
    for operation in operations + refined_operations:
        if operation["gate"] in {"rx", "ry", "rz", "cp", "mcp"} and "angle" not in operation:
            raise PlannerError(f"Planner omitted the angle for {operation['gate'].upper()}.")
    if any(qubit < 0 or qubit >= plan.num_qubits for qubit in plan.output_qubits):
        raise PlannerError("Planner selected an output qubit outside the circuit.")
    try:
        build_circuit(plan.num_qubits, operations)
        build_circuit(plan.num_qubits, refined_operations)
    except (ValueError, TypeError) as exc:
        raise PlannerError(f"Planner returned gates that Qiskit cannot build: {exc}") from exc


def run_experiment(
    request: ExperimentRequest,
    *,
    api_key: str | None = None,
    model: str = "gemini-3.8-flash",
    local_model: str | None = None,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    local_model = (local_model or os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")).strip()
    cache_key = _plan_cache_key(request.prompt, local_model, model, resolved_key)
    with _PLAN_CACHE_LOCK:
        cached_entry = _PLAN_CACHE.get(cache_key)
        if cached_entry is not None:
            _PLAN_CACHE.move_to_end(cache_key)
            plan = CircuitPlan.model_validate(cached_entry["plan"])
    cache_hit = cached_entry is not None
    local_error: str | None = cached_entry.get("local_error") if cache_hit else None
    timing: dict[str, float] = {"local_planning_seconds": 0.0, "gemini_fallback_seconds": 0.0}
    if cache_hit:
        planner_provider = f"Cached · {cached_entry['provider']}"
    else:
        try:
            stage_started = time.perf_counter()
            plan = _plan_with_ollama(request.prompt, local_model)
            _validate_plan_operations(plan)
            _check_prompt_consistency(request.prompt, plan)
            timing["local_planning_seconds"] = time.perf_counter() - stage_started
            planner_provider = f"Ollama local · {local_model}"
        except PlannerError as exc:
            timing["local_planning_seconds"] = time.perf_counter() - locals().get("stage_started", time.perf_counter())
            local_error = str(exc)
            if not resolved_key:
                raise PlannerError(f"Local planning failed ({local_error}). Add a Gemini API key to enable fallback.") from exc
            try:
                stage_started = time.perf_counter()
                plan = _plan_with_gemini(request.prompt, resolved_key, model)
                _validate_plan_operations(plan)
                _check_prompt_consistency(request.prompt, plan)
                timing["gemini_fallback_seconds"] = time.perf_counter() - stage_started
            except PlannerError as gemini_exc:
                timing["gemini_fallback_seconds"] = time.perf_counter() - stage_started
                raise PlannerError(f"Local planner failed ({local_error}); Gemini fallback failed ({gemini_exc}).") from gemini_exc
            planner_provider = f"Gemini fallback · {model}"
        with _PLAN_CACHE_LOCK:
            _PLAN_CACHE[cache_key] = {
                "plan": plan.model_dump(exclude_none=True),
                "provider": planner_provider,
                "local_error": local_error,
            }
            _PLAN_CACHE.move_to_end(cache_key)
            while len(_PLAN_CACHE) > _PLAN_CACHE_LIMIT:
                _PLAN_CACHE.popitem(last=False)
    operations = [operation.model_dump(exclude_none=True) for operation in plan.operations]
    refined_operations = [operation.model_dump(exclude_none=True) for operation in plan.refined_operations]
    try:
        logical = build_circuit(plan.num_qubits, operations)
        proposed_refinement = build_circuit(plan.num_qubits, refined_operations)
    except (ValueError, TypeError) as exc:
        raise PlannerError(f"The planner's gate plan did not validate: {exc}") from exc

    stage_started = time.perf_counter()
    try:
        refinement_verified = Operator(logical).equiv(Operator(proposed_refinement))
    except Exception:
        refinement_verified = False
    if refinement_verified:
        refinement_source = proposed_refinement
        refinement_note = "The planner proposed a rewrite and Qiskit verified unitary equivalence."
    else:
        refinement_source = logical
        refinement_note = "The proposed rewrite was not unitary-equivalent; kept the original circuit before Qiskit optimization."
    timing["equivalence_seconds"] = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    routed = _route(logical, optimize=False)
    refined = _route(refinement_source, optimize=True)
    timing["routing_seconds"] = time.perf_counter() - stage_started
    noisy_model = _noise_model(request.noise_probability)
    ideal_model = NoiseModel()
    circuit_results: dict[str, Any] = {}
    stage_started = time.perf_counter()
    for name, circuit in (("routed_logical", routed), ("refined", refined)):
        ideal = _counts(circuit, request.shots, ideal_model, request.seed)
        noisy = _counts(circuit, request.shots, noisy_model, request.seed)
        circuit_results[name] = {
            "shots": request.shots,
            "noise_probability": request.noise_probability,
            "ideal_counts": ideal,
            "noisy_counts": noisy,
            "result_label": plan.output_label,
            "logical_result_counts": _project_counts(ideal, plan.num_qubits, plan.output_qubits),
            "noisy_logical_result_counts": _project_counts(noisy, plan.num_qubits, plan.output_qubits),
        }
    timing["simulation_seconds"] = time.perf_counter() - stage_started

    routed_summary = _summary(routed, bloch_circuit=logical)
    refined_summary = _summary(refined, bloch_circuit=refinement_source)
    timing["total_seconds"] = time.perf_counter() - total_started
    timing["cache_hit"] = cache_hit
    return {
        "agent_loop": [
            {"step": "plan", "status": "complete", "detail": f"{planner_provider} interpreted the request as: {plan.explanation}"},
            {"step": "generate_circuit", "status": "complete", "detail": f"Generated {plan.num_qubits}-qubit circuit '{plan.title}' from the natural-language request."},
            {"step": "simulate_execute", "status": "complete", "detail": "Ran ideal and noisy Qiskit Aer simulations."},
            {"step": "analyze_noise_depth", "status": "complete", "detail": "Measured routing, CNOT-equivalent cost, depth, and output distributions."},
            {"step": "refine", "status": "complete", "detail": refinement_note},
        ],
        "request": request.model_dump(),
        "planner": {
            "provider": planner_provider,
            "model": local_model if planner_provider.startswith(("Ollama", "Cached · Ollama")) else model,
            "fallback_reason": local_error if "Gemini" in planner_provider else None,
            "title": plan.title,
            "explanation": plan.explanation,
            "assumptions": plan.assumptions,
            "output_qubits": plan.output_qubits,
            "output_label": plan.output_label,
            "refinement_verified": bool(refinement_verified),
        },
        "hardware": {
            "name": f"{plan.num_qubits}-qubit linear chain",
            "coupling_map": [[source, target] for source in range(plan.num_qubits - 1) for target in (source + 1, source)],
        },
        "circuits": {"routed_logical": routed_summary, "refined": refined_summary},
        "comparison": {
            "cnot_equivalent_reduction": routed_summary["cnot_equivalent_count"] - refined_summary["cnot_equivalent_count"],
            "depth_reduction": max(0, routed_summary["depth"] - refined_summary["depth"]),
            "routing_swaps_inserted": routed_summary["swap_count"],
        },
        "simulations": circuit_results,
        "timings": timing,
        "limitations": [
            "Natural-language circuit planning prefers local Ollama and falls back to Gemini when available; circuit construction, routing, equivalence checks, and simulation are performed locally with Qiskit.",
            "Noise uses a configurable depolarizing and readout model, not hardware calibration data.",
        ],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "qubit-research-circuit-api"}


@app.post("/experiments/run")
def create_experiment(request: ExperimentRequest) -> dict[str, Any]:
    try:
        return run_experiment(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Circuit execution failed: {exc}") from exc
