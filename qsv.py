import streamlit as st
import numpy as np
from typing import List, Dict, Any, Tuple

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit_aer import Aer
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.quantum_info import Statevector, DensityMatrix, partial_trace, Operator
from qiskit.qasm2 import dumps as qasm2_dumps  # ✅ Fix for Qiskit >= 1.0

# Plotly for interactive charts
import plotly.graph_objects as go

# ---------------------------------------------
# Helper functions
# ---------------------------------------------

def pretty_bitstring(i: int, n: int) -> str:
    return format(i, f"0{n}b")


def zero_state(n_qubits: int) -> np.ndarray:
    v = np.zeros(2 ** n_qubits, dtype=complex)
    v[0] = 1.0
    return v


def apply_ops(n_qubits: int, ops: List[Dict[str, Any]]) -> QuantumCircuit:
    """Build a QuantumCircuit from a list of operations.
    Each op is {name, targets: List[int], controls: List[int], theta: float|None}
    """
    qc = QuantumCircuit(n_qubits, n_qubits)
    for op in ops:
        name = op["name"]
        t = op.get("targets", [])
        c = op.get("controls", [])
        theta = op.get("theta", None)
        if name == "H":
            for q in t:
                qc.h(q)
        elif name == "X":
            for q in t:
                qc.x(q)
        elif name == "Y":
            for q in t:
                qc.y(q)
        elif name == "Z":
            for q in t:
                qc.z(q)
        elif name == "S":
            for q in t:
                qc.s(q)
        elif name == "T":
            for q in t:
                qc.t(q)
        elif name == "RX":
            for q in t:
                qc.rx(theta or 0.0, q)
        elif name == "RY":
            for q in t:
                qc.ry(theta or 0.0, q)
        elif name == "RZ":
            for q in t:
                qc.rz(theta or 0.0, q)
        elif name == "CX":
            if len(c) != 1 or len(t) != 1:
                continue
            qc.cx(c[0], t[0])
        elif name == "CZ":
            if len(c) != 1 or len(t) != 1:
                continue
            qc.cz(c[0], t[0])
        elif name == "SWAP":
            if len(t) == 2:
                qc.swap(t[0], t[1])
        elif name == "Barrier":
            qc.barrier()
    return qc


def run_statevector(qc: QuantumCircuit) -> np.ndarray:
    backend = Aer.get_backend("statevector_simulator")
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    tqc = pm.run(qc.remove_final_measurements(inplace=False))
    job = backend.run(tqc)
    result = job.result()
    sv = result.get_statevector()
    return np.asarray(sv, dtype=complex)


def run_counts(qc: QuantumCircuit, shots: int = 1000) -> Dict[str, int]:
    backend = Aer.get_backend("qasm_simulator")
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    tqc = pm.run(qc)
    job = backend.run(tqc, shots=shots)
    res = job.result()
    return dict(res.get_counts())


def single_qubit_bloch_from_statevector(sv: np.ndarray, n_qubits: int, qubit_index: int) -> Tuple[float, float, float]:
    dm = DensityMatrix(sv)
    # Trace out all except the target qubit
    keep = [qubit_index]
    traced = partial_trace(dm, [i for i in range(n_qubits) if i != qubit_index])
    rho = np.array(traced)
    # Pauli matrices
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    # Bloch components
    bx = np.real(np.trace(rho @ X))
    by = np.real(np.trace(rho @ Y))
    bz = np.real(np.trace(rho @ Z))
    return bx, by, bz


def plot_histogram(counts: Dict[str, int], n_qubits: int) -> go.Figure:
    if not counts:
        return go.Figure()
    # Sort by bitstring
    items = sorted(counts.items(), key=lambda kv: kv[0], reverse=True)
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(data=[go.Bar(x=labels, y=values)])
    fig.update_layout(title="Measurement Counts", xaxis_title="Bitstring", yaxis_title="Frequency")
    return fig


def plot_amplitudes(sv: np.ndarray, n_qubits: int) -> go.Figure:
    probs = np.abs(sv) ** 2
    labels = [pretty_bitstring(i, n_qubits) for i in range(2 ** n_qubits)]
    fig = go.Figure(data=[go.Bar(x=labels, y=probs)])
    fig.update_layout(title="Statevector Probabilities", xaxis_title="Basis State", yaxis_title="Probability")
    return fig


def plot_bloch_sphere(vec: Tuple[float, float, float], title: str = "Bloch Sphere") -> go.Figure:
    # Create a sphere surface
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    bx, by, bz = vec

    fig = go.Figure()
    fig.add_surface(x=x, y=y, z=z, opacity=0.2, showscale=False)
    # Axes
    axis_len = 1.1
    fig.add_trace(go.Scatter3d(x=[-axis_len, axis_len], y=[0, 0], z=[0, 0], mode='lines', name='X'))
    fig.add_trace(go.Scatter3d(x=[0, 0], y=[-axis_len, axis_len], z=[0, 0], mode='lines', name='Y'))
    fig.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[-axis_len, axis_len], mode='lines', name='Z'))

    # Bloch vector
    fig.add_trace(go.Scatter3d(x=[0, bx], y=[0, by], z=[0, bz], mode='lines+markers', name='State'))

    fig.update_layout(title=title, scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
                                              aspectmode='cube'))
    return fig


# ---------------------------------------------
# Streamlit UI
# ---------------------------------------------
st.set_page_config(page_title="Quantum State Visualizer", layout="wide")

st.title("🧪 Quantum State Visualizer — Advanced")
st.write(
    "Interactively build quantum circuits, simulate with AER, visualize statevectors, measurement histograms, and Bloch spheres."
)

# Session state for circuit ops
if "ops" not in st.session_state:
    st.session_state.ops: List[Dict[str, Any]] = []

# Sidebar: Global settings
with st.sidebar:
    st.header("⚙️ Settings")
    n_qubits = st.number_input("Number of qubits", min_value=1, max_value=5, value=2, step=1)
    backend_choice = st.selectbox("Backend", ["statevector", "qasm"], index=0,
                                  help="Statevector gives amplitudes; QASM gives measurement sampling.")
    shots = st.slider("Shots (QASM)", min_value=100, max_value=10000, value=1024, step=100)
    measure_all = st.checkbox("Measure all qubits at end (for QASM)", value=True)

    st.divider()
    st.header("🎛️ Add Gate")

    gate = st.selectbox("Gate", [
        "H", "X", "Y", "Z", "S", "T", "RX", "RY", "RZ", "CX", "CZ", "SWAP", "Barrier"
    ])

    targets = st.multiselect("Target qubit(s)", options=list(range(n_qubits)), default=[0])
    controls = []
    theta = None

    if gate in ["RX", "RY", "RZ"]:
        theta = st.slider("Rotation angle (radians)", min_value=-2*np.pi, max_value=2*np.pi, value=0.785398, step=0.01)
    if gate in ["CX", "CZ"]:
        controls = st.multiselect("Control qubit(s)", options=list(range(n_qubits)), default=[0])

    if st.button("➕ Add to circuit", use_container_width=True):
        st.session_state.ops.append({
            "name": gate,
            "targets": targets,
            "controls": controls,
            "theta": float(theta) if theta is not None else None,
        })

    if st.button("🧹 Clear circuit", use_container_width=True):
        st.session_state.ops.clear()

# Main two columns
left, right = st.columns([1, 1])

with left:
    st.subheader("📜 Current Circuit")
    if len(st.session_state.ops) == 0:
        st.info("No gates yet. Add some from the sidebar.")

    # Show ops in a table-like form
    if st.session_state.ops:
        for i, op in enumerate(st.session_state.ops):
            cols = st.columns([2, 2, 2, 2, 1])
            cols[0].markdown(f"**{i+1}. {op['name']}**")
            cols[1].markdown(f"Targets: {op.get('targets', [])}")
            cols[2].markdown(f"Controls: {op.get('controls', [])}")
            theta_val = op.get('theta', None)
            cols[3].markdown(f"θ: {theta_val if theta_val is not None else '-'}")
            if cols[4].button("✖", key=f"del_{i}"):
                st.session_state.ops.pop(i)
                st.experimental_rerun()

    qc = apply_ops(n_qubits, st.session_state.ops)
    if backend_choice == "qasm" and measure_all:
        qc.measure(range(n_qubits), range(n_qubits))

    st.code(qasm2_dumps(qc), language="qasm")  # ✅ Updated line

    # Try to draw circuit with matplotlib ASCII as fallback
    try:
        st.pyplot(qc.draw(output="mpl"), clear_figure=True, use_container_width=True)
    except Exception:
        st.text(qc.draw(output="text"))

with right:
    st.subheader("🧪 Simulation & Visualizations")
    run_btn = st.button("▶️ Run Simulation", use_container_width=True)

    if run_btn:
        try:
            if backend_choice == "statevector":
                sv = run_statevector(qc)
                st.success("Statevector simulation complete.")

                # Charts
                st.plotly_chart(plot_amplitudes(sv, n_qubits), use_container_width=True)

                # Bloch spheres per qubit (reduced single-qubit states)
                with st.expander("Bloch spheres (single-qubit reduced states)", expanded=(n_qubits <= 3)):
                    cols = st.columns(min(n_qubits, 3))
                    for qi in range(n_qubits):
                        bx, by, bz = single_qubit_bloch_from_statevector(sv, n_qubits, qi)
                        fig = plot_bloch_sphere((bx, by, bz), title=f"Qubit {qi}")
                        cols[qi % len(cols)].plotly_chart(fig, use_container_width=True)

            else:
                # QASM counts
                counts = run_counts(qc, shots=shots)
                st.success("QASM sampling complete.")
                st.plotly_chart(plot_histogram(counts, n_qubits), use_container_width=True)

                # Also show underlying statevector (without final measurements)
                sv = run_statevector(qc)
                st.plotly_chart(plot_amplitudes(sv, n_qubits), use_container_width=True)

        except Exception as e:
            st.error(f"Simulation error: {e}")

# Footer tips
st.divider()
st.caption(
    "Tips: Use RX/RY/RZ with angles, add CX/CZ for entanglement, switch to QASM for sampling. "
    "You can remove individual gates with ✖ and re-run."
)
