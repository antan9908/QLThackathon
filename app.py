"""Circuit generator, downloadable circuit artifacts, and a small gate builder."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from backend import (
    ExperimentRequest,
    _summary,
    build_circuit,
    run_experiment,
    simulate_circuit,
)
from circuit_builder_component import drag_drop_circuit_builder


st.set_page_config(page_title="Qubit Research · Circuit Studio", page_icon="⚛", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp { background:#f5f7f4; }
html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
.block-container { max-width:1450px; padding-top:1.4rem; }
.brand { color:#187858; font-weight:800; font-size:12px; letter-spacing:.14em; }
.hero { background:linear-gradient(115deg,#fff,#edf6ef); border:1px solid #e0e9e1; border-radius:17px; padding:23px 28px; margin:12px 0 20px; }
.hero h1 { margin:5px 0; font-size:30px; letter-spacing:-.04em; }
.hero p { margin:0; color:#718078; font-size:14px; }
.artifact { border:1px solid #e0e9e1; background:#fff; border-radius:15px; padding:16px 18px; margin:8px 0 14px; }
.label { color:#187858; font-size:10px; font-weight:800; text-transform:uppercase; letter-spacing:.14em; }
.wire { font-family:'DM Mono',monospace; color:#596a60; }
</style>
""", unsafe_allow_html=True)


def _gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if key:
        return key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        return ""

st.markdown('<div class="brand">◈ QUBIT RESEARCH / CIRCUIT STUDIO</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hero">
 <div class="label">Prompt to runnable experiment</div>
 <h1>Quantum Circuit Studio</h1>
 <p>Generate a circuit artifact, or assemble one gate by gate and simulate it with Qiskit.</p>
</div>
""", unsafe_allow_html=True)


def _artifact_controls(title: str, circuit_data: dict) -> None:
    qasm = circuit_data["openqasm3"]
    python_source = circuit_data["qiskit_python"]
    artifact_json = json.dumps(circuit_data, indent=2)
    artifact_id = hashlib.sha256(qasm.encode("utf-8")).hexdigest()[:10]
    widget_id = f"{title}_{artifact_id}"
    st.caption(f"Circuit artifact · `{artifact_id}` · Qiskit / OpenQASM 3")
    with st.expander("View generated code", expanded=False):
        code_tab, qasm_tab = st.tabs(["Qiskit Python", "OpenQASM 3"])
        with code_tab:
            st.code(python_source, language="python")
        with qasm_tab:
            st.code(qasm, language="sql")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download Python", python_source, file_name=f"{title}.py", mime="text/x-python", key=f"py_{widget_id}", width="stretch")
    d2.download_button("Download OpenQASM", qasm, file_name=f"{title}.qasm", mime="text/plain", key=f"qasm_{widget_id}", width="stretch")
    d3.download_button("Download artifact JSON", artifact_json, file_name=f"{title}.json", mime="application/json", key=f"json_{widget_id}", width="stretch")


def _show_simulation(simulation: dict, prefix: str) -> None:
    st.metric("Shots", simulation["shots"])
    logical = simulation.get("logical_result_counts")
    if logical:
        st.markdown(f"**{simulation.get('result_label') or 'Requested answer register'}**")
        noisy_logical = simulation.get("noisy_logical_result_counts", {})
        st.dataframe(
            [
                {"Answer": bits, "Ideal": count, "Noisy": noisy_logical.get(bits, 0)}
                for bits, count in logical.items()
            ],
            hide_index=True,
            width="stretch",
        )
    ideal_counts, noisy_counts = simulation["ideal_counts"], simulation["noisy_counts"]
    outcomes = sorted(set(ideal_counts) | set(noisy_counts))
    st.dataframe(
        [
            {"Outcome": bits, "Ideal": ideal_counts.get(bits, 0), "Noisy": noisy_counts.get(bits, 0)}
            for bits in outcomes
        ],
        hide_index=True,
        width="stretch",
    )
    st.bar_chart(
        {"Outcome": outcomes, "Ideal": [ideal_counts.get(bits, 0) for bits in outcomes],
         "Noisy": [noisy_counts.get(bits, 0) for bits in outcomes]},
        x="Outcome", y=["Ideal", "Noisy"], width="stretch",
    )


def _show_bloch_spheres(vectors: list[dict], *, key_prefix: str = "bloch") -> None:
    st.caption("Drag a sphere to rotate it; scroll to zoom. Each sphere shows that qubit’s reduced state. Shorter vectors indicate mixed local states, often from entanglement.")
    for start in range(0, len(vectors), 4):
        row = vectors[start : start + 4]
        columns = st.columns(len(row))
        for column, vector in zip(columns, row):
            magnitude = (vector["x"] ** 2 + vector["y"] ** 2 + vector["z"] ** 2) ** 0.5
            with column:
                figure = _bloch_figure(vector)
                st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "scrollZoom": True}, key=f"{key_prefix}_bloch_3d_q{vector['qubit']}_{start}")
                st.caption(f"Bloch-vector length {magnitude:.3f}")


def _bloch_figure(vector: dict) -> go.Figure:
    """Create an interactive 3D Bloch sphere and state vector."""
    phi = np.linspace(0, 2 * np.pi, 48)
    theta = np.linspace(0, np.pi, 28)
    xx = np.outer(np.cos(phi), np.sin(theta))
    yy = np.outer(np.sin(phi), np.sin(theta))
    zz = np.outer(np.ones_like(phi), np.cos(theta))
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=xx, y=yy, z=zz, surfacecolor=np.zeros_like(xx),
        colorscale=[[0, "#d9efe2"], [1, "#d9efe2"]], opacity=0.28,
        showscale=False, hoverinfo="skip", name="Bloch sphere",
    ))
    # Equator and three reference axes.
    angle = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(go.Scatter3d(x=np.cos(angle), y=np.sin(angle), z=np.zeros_like(angle), mode="lines", line={"color": "#8ca99a", "width": 2}, hoverinfo="skip", showlegend=False))
    for axis, color in (("x", "#d45a53"), ("y", "#4a9b69"), ("z", "#5388c7")):
        coords = {"x": [0, 0], "y": [0, 0], "z": [0, 0]}
        coords[axis] = [-1.12, 1.12]
        fig.add_trace(go.Scatter3d(**coords, mode="lines", line={"color": color, "width": 3}, hoverinfo="skip", showlegend=False))
    vx, vy, vz = vector["x"], vector["y"], vector["z"]
    fig.add_trace(go.Scatter3d(x=[0, vx], y=[0, vy], z=[0, vz], mode="lines", line={"color": "#176f50", "width": 7}, hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>", showlegend=False))
    if vx * vx + vy * vy + vz * vz > 1e-8:
        fig.add_trace(go.Cone(x=[vx], y=[vy], z=[vz], u=[vx * .001], v=[vy * .001], w=[vz * .001], anchor="tip", sizemode="absolute", sizeref=.12, colorscale=[[0, "#176f50"], [1, "#176f50"]], showscale=False, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter3d(x=[1.23, 0, 0], y=[0, 1.23, 0], z=[0, 0, 1.23], text=["X", "Y", "Z"], mode="text", textfont={"size": 12, "color": ["#d45a53", "#4a9b69", "#5388c7"]}, hoverinfo="skip", showlegend=False))
    fig.update_layout(
        title={"text": f"Qubit q{vector['qubit']}", "x": .5, "font": {"size": 15}},
        height=310, margin={"l": 0, "r": 0, "t": 38, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        scene={"xaxis": {"visible": False, "range": [-1.3, 1.3]}, "yaxis": {"visible": False, "range": [-1.3, 1.3]}, "zaxis": {"visible": False, "range": [-1.3, 1.3]}, "aspectmode": "cube", "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 1.2}}},
    )
    return fig


def _cube_trace(x: float, y: float, label: str, color: str, *, z: float = 0.0, size: float = .34) -> go.Mesh3d:
    half = size / 2
    vertices = [(x + dx * half, y + dy * half, z + dz * half) for dx, dy, dz in ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))]
    i = (0,0,4,4,0,0,1,1,2,2,3,3)
    j = (1,2,5,6,1,5,2,6,3,7,0,4)
    k = (2,3,6,7,5,4,6,5,7,6,4,7)
    xs, ys, zs = zip(*vertices)
    return go.Mesh3d(x=xs, y=ys, z=zs, i=i, j=j, k=k, color=color, opacity=.96, flatshading=True, name=label, hovertemplate=f"{label}<extra></extra>", showscale=False)


def _circuit_figure(summary: dict) -> go.Figure:
    """Render a rotatable circuit model with cuboid gate blocks and wire links."""
    qubits = int(summary["qubits"])
    gates = summary.get("gate_sequence", [])
    depth = max(1, len(gates))
    fig = go.Figure()
    colors = {"h": "#2c9b70", "cx": "#ed9d47", "cz": "#9b78d1", "cp": "#d46b9d", "swap": "#d45a53", "u": "#3888b7", "rx": "#46a5a1", "ry": "#5d9bca", "rz": "#8c77c6", "ccx": "#c87a36", "mcx": "#c87a36", "mcp": "#b46696"}
    # Wire rails run behind the gate blocks.
    for q in range(qubits):
        fig.add_trace(go.Scatter3d(x=[-.7, depth - .3], y=[q, q], z=[-.12, -.12], mode="lines+text", text=[f"q{q}", ""], textposition="middle left", line={"color": "#9aa8a0", "width": 5}, hoverinfo="skip", showlegend=False))
    vertices: list[tuple[float, float, float]] = []
    triangles_i: list[int] = []
    triangles_j: list[int] = []
    triangles_k: list[int] = []
    face_colors: list[str] = []
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_z: list[float | None] = []
    label_x: list[float] = []
    label_y: list[float] = []
    label_text: list[str] = []
    connector_x: list[float | None] = []
    connector_y: list[float | None] = []
    connector_z: list[float | None] = []
    faces = ((0,1,2),(0,2,3),(4,6,5),(4,7,6),(0,4,5),(0,5,1),(1,5,6),(1,6,2),(2,6,7),(2,7,3),(3,7,4),(3,4,0))
    cube_edges = ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
    for step, gate in enumerate(gates):
        wires = gate["qubits"]
        name = gate["gate"].upper()
        params = gate.get("params", [])
        label = name if not params else f"{name}\n{params[0]:.2f}"
        color = colors.get(gate["gate"], "#557a70")
        y = wires[-1]
        half = .24
        local_corners = ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))
        corners = [(step + dx * half, y + dy * half, .06 + dz * half) for dx, dy, dz in local_corners]
        base = len(vertices)
        vertices.extend(corners)
        for a, b, c in faces:
            triangles_i.append(base + a); triangles_j.append(base + b); triangles_k.append(base + c)
            face_colors.append(color)
        for left, right in cube_edges:
            edge_x.extend([corners[left][0], corners[right][0], None])
            edge_y.extend([corners[left][1], corners[right][1], None])
            edge_z.extend([corners[left][2], corners[right][2], None])
        label_x.append(float(step)); label_y.append(float(y)); label_text.append(label)
        if len(wires) > 1:
            connector_x.extend([float(step), float(step), None])
            connector_y.extend([float(min(wires)), float(max(wires)), None])
            connector_z.extend([-.02, -.02, None])
    if vertices:
        xs, ys, zs = zip(*vertices)
        fig.add_trace(go.Mesh3d(x=xs, y=ys, z=zs, i=triangles_i, j=triangles_j, k=triangles_k, facecolor=face_colors, flatshading=True, hoverinfo="skip", showscale=False, name="Gate blocks"))
        fig.add_trace(go.Scatter3d(x=edge_x, y=edge_y, z=edge_z, mode="lines", line={"color": "#27483c", "width": 2}, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter3d(x=label_x, y=label_y, z=[.42] * len(label_x), text=label_text, mode="text", textfont={"size": 9, "color": "#173d2e"}, hoverinfo="skip", showlegend=False))
    if connector_x:
        fig.add_trace(go.Scatter3d(x=connector_x, y=connector_y, z=connector_z, mode="lines", line={"color": "#698277", "width": 4}, hoverinfo="skip", showlegend=False))
    fig.update_layout(
        height=max(390, 90 * qubits), margin={"l": 0, "r": 0, "t": 34, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)", title={"text": "3D circuit model · drag to rotate", "x": .02, "font": {"size": 15}},
        scene={"xaxis": {"title": "Gate order", "tickmode": "linear", "dtick": 1, "range": [-.8, depth - .2], "backgroundcolor": "#f6f8f6", "gridcolor": "#dfe7e1"}, "yaxis": {"title": "Qubit", "tickmode": "linear", "dtick": 1, "range": [-.6, qubits - .4], "backgroundcolor": "#f6f8f6", "gridcolor": "#dfe7e1"}, "zaxis": {"visible": False, "range": [-.45, .55], "backgroundcolor": "#f6f8f6", "gridcolor": "#dfe7e1"}, "aspectmode": "manual", "aspectratio": {"x": max(1.2, depth * .4), "y": max(1, qubits * .5), "z": .45}, "camera": {"eye": {"x": 1.55, "y": -1.7, "z": 1.5}}},
    )
    return fig


def _visual_grid(num_qubits: int, operations: list[dict]) -> None:
    """Render the ordered gates as a compact wire-by-wire circuit grid."""
    steps = max(1, len(operations))
    cells = []
    for wire in range(num_qubits):
        row = [f"<th class='wire'>q{wire}</th>"]
        for step in range(steps):
            symbol = "—"
            if step < len(operations):
                op = operations[step]
                gate, wires = op["gate"], op["qubits"]
                if wire in wires:
                    if gate == "cx":
                        symbol = "●" if wire == wires[0] else "⊕"
                    elif gate == "cz":
                        symbol = "●"
                    elif gate == "cp":
                        symbol = "●" if wire == wires[0] else "P"
                    elif gate == "swap":
                        symbol = "×"
                    else:
                        symbol = gate.upper()
            row.append(f"<td><span class='gate-cell'>{symbol}</span></td>")
        cells.append("<tr>" + "".join(row) + "</tr>")
    header = "<tr><th>Wire</th>" + "".join(f"<th>Step {i + 1}</th>" for i in range(steps)) + "</tr>"
    st.markdown(
        "<style>.grid-scroll{overflow-x:auto}.circuit-grid{border-collapse:separate;border-spacing:6px;min-width:100%}"
        ".circuit-grid th{font:11px 'DM Mono',monospace;color:#718078;text-align:center;padding:4px 8px}"
        ".circuit-grid td{text-align:center;background:linear-gradient(transparent 48%,#89978e 48%,#89978e 52%,transparent 52%);min-width:62px}"
        ".gate-cell{display:inline-grid;place-items:center;min-width:36px;height:30px;padding:0 5px;border:1px solid #b6d8c5;"
        "border-radius:7px;background:#e7f4ec;color:#176f50;font:bold 12px 'DM Mono',monospace}</style>"
        f"<div class='grid-scroll'><table class='circuit-grid'>{header}{''.join(cells)}</table></div>",
        unsafe_allow_html=True,
    )


def _show_circuit_artifact(title: str, summary: dict, simulation: dict | None = None) -> None:
    st.markdown(f'<div class="artifact"><div class="label">Generated circuit artifact</div><h3>{title}</h3><span class="wire">{summary["qubits"]} qubits · depth {summary["depth"]} · {summary["cnot_equivalent_count"]} CNOT-equivalent gates</span></div>', unsafe_allow_html=True)
    circuit_tab, bloch_tab, simulation_tab = st.tabs(["3D circuit & exports", "3D Bloch spheres", "Simulation results"])
    with circuit_tab:
        st.plotly_chart(_circuit_figure(summary), width="stretch", config={"displayModeBar": True, "scrollZoom": True}, key=f"circuit_3d_{title.lower().replace(' ', '_')}_{hashlib.sha256(summary['openqasm3'].encode()).hexdigest()[:8]}")
        st.code(summary["circuit_text"], language="text")
        with st.expander("Gate breakdown"):
            st.json(summary["gate_counts"])
        _artifact_controls(title.lower().replace(" ", "_"), summary)
    with bloch_tab:
        _show_bloch_spheres(summary["bloch_vectors"], key_prefix=title.lower().replace(" ", "_"))
    with simulation_tab:
        if simulation is not None:
            _show_simulation(simulation, title.lower().replace(" ", "_"))


generate_tab, builder_tab = st.tabs(["Prompt generator", "Circuit builder"])

with generate_tab:
    with st.sidebar:
        st.subheader("Generated experiment")
        prompt = st.text_area(
            "Natural-language objective",
            value="Create a 3-qubit GHZ state optimized for linear hardware connectivity",
            height=105,
        )
        shots = st.select_slider("Shots", options=[256, 512, 1024, 2048, 4096], value=2048)
        noise_percent = st.slider("Gate noise", min_value=0.0, max_value=5.0, value=1.0, step=0.25)
        if _gemini_api_key():
            st.caption("Planner priority · local Ollama → Gemini fallback")
        else:
            st.caption("Planner · local Ollama (Gemini fallback is not configured)")
        generate = st.button("Generate circuit artifact", type="primary", width="stretch")

    if "experiment" not in st.session_state:
        st.session_state.experiment = None
    if generate:
        try:
            with st.spinner("Planning, routing, and simulating with Qiskit…"):
                st.session_state.experiment = run_experiment(
                    ExperimentRequest(prompt=prompt, shots=int(shots), noise_probability=noise_percent / 100),
                    api_key=_gemini_api_key(),
                )
            st.session_state.generator_error = None
        except Exception as exc:
            st.session_state.generator_error = str(exc)
    if st.session_state.get("generator_error"):
        st.error(st.session_state.generator_error)

    result = st.session_state.experiment
    if result is None:
        st.info("Try the example prompt from the sidebar. Generated circuits appear here as downloadable artifacts.")
    else:
        st.markdown(f"> {result['request']['prompt']}")
        st.markdown(f"### {result['planner']['title']}")
        st.write(result["planner"]["explanation"])
        if result["planner"]["assumptions"]:
            with st.expander("Planner assumptions"):
                for assumption in result["planner"]["assumptions"]:
                    st.write(f"• {assumption}")
        st.caption(f"Plan from {result['planner']['provider']} · refinement unitary verified: {'yes' if result['planner']['refinement_verified'] else 'no'}")
        timings = result.get("timings", {})
        if timings:
            cache_status = "cached plan" if timings.get("cache_hit") else "new plan"
            st.caption(
                f"Timings · {cache_status} · local planner {timings.get('local_planning_seconds', 0):.2f}s · "
                f"Gemini fallback {timings.get('gemini_fallback_seconds', 0):.2f}s · "
                f"routing {timings.get('routing_seconds', 0):.2f}s · simulation {timings.get('simulation_seconds', 0):.2f}s · "
                f"total {timings.get('total_seconds', 0):.2f}s"
            )
            with st.expander("Full timing breakdown"):
                for stage in ("local_planning_seconds", "gemini_fallback_seconds", "equivalence_seconds", "routing_seconds", "simulation_seconds", "total_seconds"):
                    st.write(f"{stage.replace('_seconds', '').replace('_', ' ').title()}: {timings.get(stage, 0):.3f}s")
                st.write(f"Plan cache hit: {'yes' if timings.get('cache_hit') else 'no'}")
        if result["planner"].get("fallback_reason"):
            with st.expander("Why Gemini fallback was used"):
                st.write(result["planner"]["fallback_reason"])
        st.markdown("**Agent loop:** `Plan` → `Generate Circuit` → `Simulate / Execute` → `Analyze Noise / Depth` → `Refine`")
        st.caption("Linear hardware: q0 ↔ q1 ↔ q2")
        a, b = st.columns(2)
        a.metric("Routing SWAPs", result["comparison"]["routing_swaps_inserted"])
        b.metric("CNOT-equivalent reduction", result["comparison"]["cnot_equivalent_reduction"])
        routed, refined = st.tabs(["Routed circuit", "Refined circuit"])
        with routed:
            _show_circuit_artifact("Routed GHZ Circuit", result["circuits"]["routed_logical"], result["simulations"]["routed_logical"])
        with refined:
            _show_circuit_artifact("Refined GHZ Circuit", result["circuits"]["refined"], result["simulations"]["refined"])


with builder_tab:
    st.markdown("### Build a circuit")
    st.caption("Drag gates from the shelf onto qubit wires. Place gates across steps to build the circuit like a block workspace.")
    num_qubits = st.number_input("Qubits", min_value=1, max_value=8, value=3, step=1, key="builder_qubits")
    if "builder_ops" not in st.session_state:
        st.session_state.builder_ops = []

    # Upgrade any circuit data saved by the previous menu-based builder.
    for index, operation in enumerate(st.session_state.builder_ops):
        operation.setdefault("id", f"legacy-{index}")
        operation.setdefault("column", index)
        operation.setdefault("order", index)
    if "builder_columns" not in st.session_state:
        st.session_state.builder_columns = max(
            5, max((op["column"] for op in st.session_state.builder_ops), default=0) + 1
        )
    component_state = drag_drop_circuit_builder(
        num_qubits=int(num_qubits),
        operations=st.session_state.builder_ops,
        columns=st.session_state.builder_columns,
        key="drag_drop_circuit_builder",
    )
    component_changed = False
    if component_state.operations is not None and component_state.operations != st.session_state.builder_ops:
        st.session_state.builder_ops = component_state.operations
        st.session_state.builder_result = None
        component_changed = True
    if component_state.columns is not None and component_state.columns != st.session_state.builder_columns:
        st.session_state.builder_columns = component_state.columns
        component_changed = True
    if component_changed:
        st.rerun()
    builder_ops = st.session_state.builder_ops

    try:
        custom_circuit = build_circuit(int(num_qubits), builder_ops)
        custom_summary = _summary(custom_circuit)
        if not builder_ops:
            st.caption("Drop a gate onto the grid to get started.")
        st.markdown("#### 3D circuit model")
        st.plotly_chart(_circuit_figure(custom_summary), width="stretch", config={"displayModeBar": True, "scrollZoom": True}, key=f"builder_circuit_3d_{hashlib.sha256(custom_summary['openqasm3'].encode()).hexdigest()[:8]}")
        st.markdown("#### Qiskit circuit view")
        st.code(custom_summary["circuit_text"], language="text")
        st.subheader("Bloch spheres")
        _show_bloch_spheres(custom_summary["bloch_vectors"], key_prefix="builder")
        if builder_ops:
            st.caption("Sequence: " + " → ".join(
                f"{op['gate'].upper()} " + ",".join(f"q{wire}" for wire in op["qubits"])
                + (f" ({op['angle']:.2f} rad)" if "angle" in op else "")
                for op in builder_ops
            ))
        sim_left, sim_mid, sim_right = st.columns([1, 1, 2])
        builder_shots = sim_left.selectbox("Simulation shots", [256, 512, 1024, 2048, 4096], index=3, key="builder_shots")
        builder_noise = sim_mid.slider("Noise (%)", 0.0, 5.0, 1.0, 0.25, key="builder_noise")
        run_custom = sim_right.button("Simulate this circuit", type="primary", key="simulate_custom", width="stretch")
        if run_custom:
            st.session_state.builder_result = simulate_circuit(
                custom_circuit, shots=int(builder_shots), noise_probability=builder_noise / 100
            )
        _artifact_controls("custom_circuit", custom_summary)
        if st.session_state.get("builder_result"):
            st.subheader("Builder simulation")
            _show_simulation(st.session_state.builder_result, "builder")
    except ValueError as exc:
        st.error(str(exc))
