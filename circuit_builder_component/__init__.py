"""Drag-and-drop gate palette and wire grid for the Streamlit circuit builder."""

from pathlib import Path

import streamlit as st


_ASSETS = Path(__file__).parent
_COMPONENT = st.components.v2.component(
    name="qubit_research.drag_drop_circuit_builder",
    html=(_ASSETS / "component.html").read_text(encoding="utf-8"),
    css=(_ASSETS / "component.css").read_text(encoding="utf-8"),
    js=(_ASSETS / "component.js").read_text(encoding="utf-8"),
)


def drag_drop_circuit_builder(*, num_qubits: int, operations: list[dict], columns: int = 5, key: str):
    """Mount the component and return its current circuit edit state."""
    state = _COMPONENT(
        data={"num_qubits": num_qubits, "operations": operations, "columns": columns},
        default={"operations": operations, "columns": columns},
        on_operations_change=lambda: None,
        on_columns_change=lambda: None,
        key=key,
        width="stretch",
        height=620,
    )
    return state
