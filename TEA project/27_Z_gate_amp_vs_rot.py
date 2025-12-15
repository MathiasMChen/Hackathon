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
    operation_x180_or_any_90: Literal["z180", "z90", "-z90"] = "z180"
    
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

node = QualibrationNode(name="27_Z_gate_amp_vs_rot_unfolded", parameters=Parameters())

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
N_reps = 6 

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
                qubit.xy.play("x90")             
                qubit.align()
                
                # Apply Z-pulse N=6 times
                with for_(count[i], 0, count[i] < N_reps, count[i] + 1):
                    qubit.z.play(operation, amplitude_scale=a[i])
                    
                qubit.align()
                qubit.xy.play("x90")             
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
            "abs_amp": (["qubit", "amp"], np.array([q.z.operations[operation].amplitude * amps for q in qubits]))
        })
    else:
        ds, machine, json_data, qubits, node.parameters = load_dataset(node.parameters.load_data_id, parameters=node.parameters)
    
    node.results = {"ds": ds}
    # %% {Data_analysis}
    # 1. Select Data Source
    if state_discrimination:
        # Use state (0 to 1)
        y_data = ds.state.sel(qubit=qubits[0].name).values # Select single qubit for fit
    else:
        # Use I quadrature (Volts)
        y_data = ds.I.sel(qubit=qubits[0].name).values
        
    x_data_mV = ds.abs_amp.sel(qubit=qubits[0].name).values * 1e3
    
    # 2. Define the Direct Cosine Model
    # Signal = Offset + Visibility * cos( N * (a*A^2 + b*A) ) 
    # Note: We often assume c=0 (Angle=0 at Amp=0), or let it float if there's offset.
    # We fit for 'a' and 'b' which are the physics we want.
    
    def cosine_model(amp_mV, a, b, offset, visibility):
        # The Angle per single pulse is (a*A^2 + b*A)
        # The total angle is N_reps * Angle
        # We convert angle to radians for the cos function
        single_pulse_angle_rad = np.deg2rad(a * amp_mV**2 + b * amp_mV)
        return offset + visibility * np.cos(N_reps * single_pulse_angle_rad)

    # 3. Intelligent Initial Guess (Crucial for Cosine Fit)
    # We guess the frequency by looking at the chevron or FFT, but simple guesses work:
    # a ~ 0 (dominantly linear), b ~ estimated from chevron period.
    # Guess b: Period T is approx 20mV (from chevron). b ~ 360/20 = 18 deg/mV.
    est_offset = np.mean(y_data)
    est_vis = (np.max(y_data) - np.min(y_data)) / 2
    
    # Search range for Linear Slope 'b' (deg/mV) and Quadratic 'a' (deg/mV^2)
    # Based on your plots, b seems to be between 0 and 20 deg/mV. a is small.
    b_search = np.linspace(0.1, 30, 50) 
    a_search = np.linspace(-0.5, 0.5, 20)
    
    best_loss = np.inf
    best_p0 = [0, 10, est_offset, est_vis]

    for a_guess in a_search:
        for b_guess in b_search:
            # Calculate residual for this guess
            y_guess = cosine_model(x_data_mV, a_guess, b_guess, est_offset, est_vis)
            loss = np.sum((y_data - y_guess)**2)
            if loss < best_loss:
                best_loss = loss
                best_p0 = [a_guess, b_guess, est_offset, est_vis]
    
    # 4. Perform the Fit
    try:
        popt, pcov = curve_fit(cosine_model, x_data_mV, y_data, p0=best_p0)
        a_fit, b_fit, off_fit, vis_fit = popt
        print(f"Fit Successful: a={a_fit:.4e}, b={b_fit:.4e}")
    except Exception as e:
        print(f"Fit failed: {e}")
        popt = best_p0

    # 5. Extract the Calibration Curve
    # Now we just plot the part inside the cosine: aA^2 + bA
    x_fit = np.linspace(x_data_mV.min(), x_data_mV.max(), 100)
    y_fit_angle = abs(a_fit * x_fit**2 + b_fit * x_fit)

    # %% {Plotting}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: The Raw Data + Cosine Fit (Verify the fit works)
    ax1.plot(x_data_mV, y_data, '.', label='Raw Data')
    ax1.plot(x_fit, cosine_model(x_fit, *popt), 'r-', label='Cosine Model')
    ax1.set_title(f"Raw Signal (N={N_reps})")
    ax1.set_xlabel("Amplitude [mV]")
    ax1.set_ylabel("Measured Signal")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: The Extracted Calibration Curve (What you want)
    ax2.plot(x_fit, y_fit_angle, 'b-', linewidth=2, label=f'Extracted Angle')
    ax2.axhline(180, color='k', linestyle='--', label='180 deg')
    
    # Add dots for "Inferred" data points (optional, maps raw signal back to angle)
    # This is just for visualization confidence
    # We map raw signal to phase using the fitted Offset/Visibility
    y_norm = (y_data - off_fit) / vis_fit
    y_norm = np.clip(y_norm, -1, 1)
    y_inferred_angle = np.degrees(np.arccos(y_norm)) 
    # Note: This inferred angle is wrapped (0-180). We rely on the red line for truth.
    
    ax2.set_title("Calibrated Z-Gate Curve")
    ax2.set_xlabel("Amplitude [mV]")
    ax2.set_ylabel("Single Pulse Rotation [deg]")
    formula_text = f"$\\phi(A) = {-a_fit:.4f} A^2 + {-b_fit:.2f} A$"
    ax2.text(0.05, 0.9, formula_text, transform=ax2.transAxes, 
             fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    node.results["figure"] = fig

    # %% {Save_results}
    node.results["calibration_coeffs"] = [a_fit, b_fit, 0] # c is 0
    node.save()
    node.outcomes = {q.name: "successful" for q in qubits}
    node.results["initial_parameters"] = node.parameters.model_dump()
    node.machine = machine
    node.save()