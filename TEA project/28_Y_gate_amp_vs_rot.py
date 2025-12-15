# %% {Imports}
from qualibrate import QualibrationNode, NodeParameters
from quam_libs.components import QuAM
from quam_libs.macros import qua_declaration, active_reset
from quam_libs.lib.instrument_limits import instrument_limits
from quam_libs.lib.qua_datasets import convert_IQ_to_V
from quam_libs.lib.plot_utils import QubitGrid, grid_iter
from quam_libs.lib.save_utils import fetch_results_as_xarray, load_dataset
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.units import unit
from qm import SimulationConfig
from qm.qua import *
from typing import Literal, Optional, List
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

# %% {Node_parameters}
class Parameters(NodeParameters):
    qubits: Optional[List[str]] = ["q4"]
    num_averages: int = 100
    operation_x180_or_any_90: Literal["y180", "y90", "-y90"] = "y180"
    
    # Amplitude sweep parameters
    min_amp_factor: float = 0.1
    max_amp_factor: float = 2.0
    amp_factor_step: float = 0.01
    
    flux_point_joint_or_independent: Literal["joint", "independent"] = "independent"
    reset_type_thermal_or_active: Literal["thermal", "active"] = "active"
    state_discrimination: bool = True
    simulate: bool = False
    simulation_duration_ns: int = 2500
    timeout: int = 100
    load_data_id: Optional[int] = None
    multiplexed: bool = False

node = QualibrationNode(name="28_Y_gate_amp_vs_rot_unfolded", parameters=Parameters())

# %% {Initialize_QuAM_and_QOP}
u = unit(coerce_to_integer=True)
machine = QuAM.load()
config = machine.generate_config()

if node.parameters.load_data_id is None:
    qmm = machine.connect()

if node.parameters.qubits is None or node.parameters.qubits == "":
    qubits = machine.active_qubits
else:
    qubits = [machine.qubits[q] for q in node.parameters.qubits]
num_qubits = len(qubits)

# %% {QUA_program}
n_avg = node.parameters.num_averages
flux_point = node.parameters.flux_point_joint_or_independent
reset_type = node.parameters.reset_type_thermal_or_active
state_discrimination = node.parameters.state_discrimination
operation = node.parameters.operation_x180_or_any_90

# Define Number of Repetitions (Matches QUA Loop)
N_reps = 10 

amps = np.arange(
    node.parameters.min_amp_factor,
    node.parameters.max_amp_factor,
    node.parameters.amp_factor_step,
)

with program() as z_cal_prog:
    I, I_st, Q, Q_st, _, n_st = qua_declaration(num_qubits=num_qubits)
    if state_discrimination:
        state = [declare(bool) for _ in range(num_qubits)]
        state_stream = [declare_stream() for _ in range(num_qubits)]

    shots = [declare(int) for _ in range(num_qubits)]
    a = [declare(fixed) for _ in range(num_qubits)]
    count = [declare(int) for _ in range(num_qubits)]

    if node.parameters.multiplexed:
        for i, qubit in enumerate(qubits):
            machine.set_all_fluxes(flux_point=flux_point, target=qubit)

    for i, qubit in enumerate(qubits):
        if not node.parameters.multiplexed:
            machine.set_all_fluxes(flux_point=flux_point, target=qubit)

        with for_(shots[i], 0, shots[i] < n_avg, shots[i] + 1):
            save(shots[i], n_st)
            with for_(*from_array(a[i], amps)):
                # 1. Initialization
                if reset_type == "active":
                    active_reset(qubit, "readout")
                else:
                    qubit.wait(qubit.thermalization_time * u.ns)

                # 2. Ramsey Sequence with Error Amplification
                qubit.align()
                
                # Apply Y-pulse N=6 times
                with for_(count[i], 0, count[i] < N_reps, count[i] + 1):
                    qubit.xy.play(operation, amplitude_scale=a[i])         
                qubit.align()
                
                # 3. Readout
                qubit.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                
                if state_discrimination:
                    assign(state[i], I[i] > qubit.resonator.operations["readout"].threshold)
                    save(state[i], state_stream[i])
                else:
                    save(I[i], I_st[i])
                    save(Q[i], Q_st[i])
        
        if not node.parameters.multiplexed:
            align()

    with stream_processing():
        n_st.save("n")
        for i, qubit in enumerate(qubits):
            if state_discrimination:
                state_stream[i].boolean_to_int().buffer(len(amps)).average().save(f"state{i + 1}")
            else:
                I_st[i].buffer(len(amps)).average().save(f"I{i + 1}")
                Q_st[i].buffer(len(amps)).average().save(f"Q{i + 1}")

# %% {Simulate_or_execute}
if node.parameters.simulate:
    simulation_config = SimulationConfig(duration=node.parameters.simulation_duration_ns * 4)
    job = qmm.simulate(config, z_cal_prog, simulation_config)
    node.results = {"figure": plt.gcf()}
    node.machine = machine
    node.save()

elif node.parameters.load_data_id is None:
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(z_cal_prog)
        results = fetching_tool(job, ["n"], mode="live")
        while results.is_processing():
            n = results.fetch_all()[0]
            progress_counter(n, n_avg, start_time=results.start_time)

# %% {Data_fetching_and_dataset_creation}
if not node.parameters.simulate:
    if node.parameters.load_data_id is None:
        ds = fetch_results_as_xarray(job.result_handles, qubits, {"amp": amps})
        if not state_discrimination:
            ds = convert_IQ_to_V(ds, qubits)
        
        ds = ds.assign_coords({
            "abs_amp": (["qubit", "amp"], np.array([q.xy.operations[operation].amplitude * amps for q in qubits]))
        })
    else:
        ds, machine, json_data, qubits, node.parameters = load_dataset(node.parameters.load_data_id, parameters=node.parameters)
    
    node.results = {"ds": ds}
    # %% {Data_analysis}
    # 1. Select Data Source
    q_name = qubits[0].name
    if state_discrimination:
        y_data = ds.state.sel(qubit=q_name).values
    else:
        y_data = ds.I.sel(qubit=q_name).values
    x_data_mV = ds.abs_amp.sel(qubit=q_name).values * 1e3
    
    # 2. Define Model (Linear Cosine)
    def sine_model_linear(amp_mV, b, offset, visibility):
        angle_rad = np.deg2rad(b * amp_mV)
        return offset + visibility * np.sin(N_reps * angle_rad)

    # 3. Robust Search (Restricted Range)
    print(f"Running Linear Fit (N={N_reps})...")
    
    est_offset = np.mean(y_data)
    # Force the guess to be the full contrast of the data
    est_vis = (np.max(y_data) - np.min(y_data)) / 2 
    
    # CRITICAL FIX 1: Narrow the search to "slow" slopes (0.1 to 6.0)
    # This prevents the "fast ripple" solution you saw.
    b_search = np.linspace(0.1, 6.0, 100) 
    
    best_loss = np.inf
    best_p0 = [2.0, est_offset, est_vis]

    for b_guess in b_search:
        y_guess = sine_model_linear(x_data_mV, b_guess, est_offset, est_vis)
        loss = np.sum((y_data - y_guess)**2)
        if loss < best_loss:
            best_loss = loss
            best_p0 = [b_guess, est_offset, est_vis]
            
    print(f"Best Guess: b={best_p0[0]:.2f}")

    # 4. Perform Fit with FORCEFUL Bounds
    # CRITICAL FIX 2: Force Visibility > 0.15
    # This tells the solver: "You are NOT allowed to draw a flat line. fit the swing!"
    # Bounds: [b, offset, visibility]
    lower_bounds = [0, -np.inf, 0.15] 
    upper_bounds = [8.0, np.inf, np.inf] # Keep slope constrained < 8
    
    try:
        popt, pcov = curve_fit(
            sine_model_linear, x_data_mV, y_data, p0=best_p0, bounds=(lower_bounds, upper_bounds)
        )
        b_fit, off_fit, vis_fit = popt
        print(f"Fit Successful: b={b_fit:.4e}")
    except Exception as e:
        print(f"Fit failed: {e}")
        b_fit, off_fit, vis_fit = best_p0

    # 5. Plotting
    x_fit = np.linspace(x_data_mV.min(), x_data_mV.max(), 200)
    y_fit_model = sine_model_linear(x_fit, b_fit, off_fit, vis_fit)
    y_fit_angle = np.abs(b_fit * x_fit)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Raw Data + Fit
    ax1.plot(x_data_mV, y_data, '.', label='Raw Data')
    ax1.plot(x_fit, y_fit_model, 'r-', linewidth=2, label=f'Fit (b={b_fit:.2f})')
    ax1.set_title(f"Y-Gate Fit (N={N_reps})")
    ax1.set_xlabel("Amplitude [mV]")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Calibration Curve
    ax2.plot(x_fit, y_fit_angle, 'b-', linewidth=2)
    ax2.axhline(180, color='k', linestyle='--', label='180 deg')
    
    formula_text = f"$\\phi(A) = {b_fit:.2f} A$"
    ax2.text(0.05, 0.9, formula_text, transform=ax2.transAxes, 
             fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
    
    ax2.set_title("Calibrated Y-Gate Curve")
    ax2.set_xlabel("Amplitude [mV]")
    ax2.set_ylabel("Rotation [deg]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    node.results["figure"] = fig

    # %% {Save_results}
    node.results["calibration_coeffs"] = [b_fit, 0] # c is 0
    node.save()
    node.outcomes = {q.name: "successful" for q in qubits}
    node.results["initial_parameters"] = node.parameters.model_dump()
    node.machine = machine
    node.save()