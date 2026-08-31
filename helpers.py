import copy
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from tqdm import tqdm
from NeuLVM import NeuLVM

@torch.no_grad()
def construct_async_initial_state(model, J, firing_rate_hz=20.0, seed=0, history_ms=1000.0):
    torch.manual_seed(seed)
    device, dtype = model.J.device, model.J.dtype
    N, D = int(model.N), int(model.delay_bins)
    J = torch.as_tensor(J, dtype=dtype, device=device)
    dt, target_rate = float(model.dt), float(firing_rate_hz)
    p_bin = target_rate * dt
    
    I_syn = torch.tensor(target_rate, dtype=dtype, device=device)
    h = torch.as_tensor(model.U_r, dtype=dtype, device=device) + J * I_syn / model.amem
    
    min_age_bins = int(model.a_max)
    max_age_bins = max(min_age_bins, int(2.0 / dt))
    age_grid = torch.arange(max_age_bins, dtype=dtype, device=device) * dt
    
    leak_factor = (1.0 - dt * model.amem)
    V_by_age = h * (1.0 - torch.pow(leak_factor, torch.arange(max_age_bins, dtype=dtype, device=device)))
    V_next_by_age = V_by_age + dt * (model.U_r - V_by_age) * model.amem + dt * J * I_syn
    
    lambda_next_by_age = torch.exp(V_next_by_age - model.theta)
    p_fire_next_by_age = torch.clamp(-torch.expm1(-lambda_next_by_age * dt), min=0.0, max=1.0)
    
    survival = torch.ones(max_age_bins, dtype=dtype, device=device)
    survival[1:] = torch.cumprod(1.0 - p_fire_next_by_age[:-1], dim=0)
    survival = torch.clamp(survival, min=0.0)
    
    age_probability = survival / survival.sum()
    cdf_age = torch.cumsum(age_probability, dim=0)
    quantiles = (torch.arange(N, dtype=dtype, device=device) + 0.5) / N
    sampled_age_bins = torch.clamp(torch.searchsorted(cdf_age, quantiles), min=0, max=max_age_bins - 1)
    
    permutation = torch.randperm(N, device=device)
    sampled_age_bins = sampled_age_bins[permutation]
    V = V_by_age[sampled_age_bins].clone()
    n_history = torch.full((D,), N * p_bin, dtype=dtype, device=device)
    
    return n_history, V, I_syn

@torch.no_grad()
def simulate_microscopic_segment(model, T, state, J=None, store_spikes=True):
    device, dtype = model.J.device, model.J.dtype
    N, D = int(model.N), model.delay_bins
    J = model.J if J is None else torch.as_tensor(J, dtype=dtype, device=device)
    
    n_history = state["n_history"].detach().clone().to(device=device, dtype=dtype)
    V = state["V"].detach().clone().to(device=device, dtype=dtype)
    I_syn = torch.as_tensor(state["I_syn"], dtype=dtype, device=device).clone()
    
    n_segment = torch.zeros(T, dtype=dtype, device=device)
    spikes = torch.zeros((N, T), dtype=torch.bool, device=device) if store_spikes else None
    
    for t in range(T):
        n_delayed = n_history[0]
        I_syn = model.exp_syn * I_syn + (1.0 - model.exp_syn) * (n_delayed / model.N) / model.dt
        V = V + model.dt * (model.U_r - V) * model.amem + model.dt * J * I_syn
        
        lam = torch.exp(V - model.theta)
        p_fire = -torch.expm1(-lam * model.dt)
        spike_t = torch.rand_like(p_fire) < p_fire
        n_t = spike_t.sum().to(dtype)
        
        if store_spikes:
            spikes[:, t] = spike_t
            
        n_segment[t] = n_t
        V[spike_t] = 0.0
        n_history = torch.cat([n_history[1:], n_t.reshape(1)])
        
    return spikes, n_segment, {"n_history": n_history, "V": V, "I_syn": I_syn}

@torch.no_grad()
def mean_spiketrain_psd(spikes, dt, batch_size=32):
    N, T = spikes.shape
    frequency = np.fft.rfftfreq(T, d=dt)
    power_sum, neurons_processed = None, 0
    
    for begin in range(0, N, batch_size):
        end = min(begin + batch_size, N)
        x = spikes[begin:end].to(dtype=torch.float64)
        x = x - x.mean(dim=1, keepdim=True)
        X = torch.fft.rfft(x, dim=1)
        power = (X.abs().square() / T).sum(dim=0)
        
        power_sum = power if power_sum is None else power_sum + power
        neurons_processed += end - begin
        
    mean_power = (power_sum / neurons_processed).detach().cpu().numpy()
    return frequency, mean_power

@torch.no_grad()
def simulate_async_trial(model, J, duration_s=1.0, firing_rate_hz=20.0, seed=0):
    n_history, V0, I_syn0 = construct_async_initial_state(model=model, J=J, firing_rate_hz=firing_rate_hz, seed=seed)
    T = int(duration_s / model.dt)
    return model.generate_microscopic_data(T=T, initial_n_history=n_history, initial_V=V0, initial_I_syn=I_syn0, J=J)

def population_psd(n, dt):
    x = n.detach().cpu().double().numpy()
    x = x - x.mean()
    spectrum = np.fft.rfft(x)
    power = (np.abs(spectrum) ** 2) / len(x)
    frequency = np.fft.rfftfreq(len(x), d=dt)
    return frequency, power

@torch.no_grad()
def mean_spiketrain_psd_continuous(model, J, n_segments=20, segment_s=12.0, firing_rate_hz=20.0, seed=0, fft_batch_size=32, return_first_segment=False, show_progress=False):
    T_segment = int(segment_s / model.dt)
    n_history, V0, I_syn0 = construct_async_initial_state(model=model, J=J, firing_rate_hz=firing_rate_hz, seed=seed)
    state = {"n_history": n_history, "V": V0, "I_syn": I_syn0}
    psd_sum, frequency, first_segment_spikes = None, None, None
    segment_iterator = range(n_segments)
    
    if show_progress:
        segment_iterator = tqdm(segment_iterator, desc=f"J={float(J):.0f} mV segments", leave=False)
        
    for segment_id in segment_iterator:
        spikes, _, state = simulate_microscopic_segment(model=model, T=T_segment, state=state, J=J, store_spikes=True)
        if segment_id == 0 and return_first_segment:
            first_segment_spikes = spikes.detach().cpu().clone()
            
        frequency, power = mean_spiketrain_psd(spikes=spikes, dt=model.dt, batch_size=fft_batch_size)
        psd_sum = power if psd_sum is None else psd_sum + power
        
    mean_power = psd_sum / n_segments
    return (frequency, mean_power, first_segment_spikes) if return_first_segment else (frequency, mean_power)

def run_panel_c_recovery(model_kwargs, J_values=(59., 60., 61., 62., 63., 64., 65.), n_trials=3, q=6, trial_s=1.0, async_rate_hz=20.0, fit_kwargs=None, seed=0):
    fit_kwargs = fit_kwargs or {}
    results = []
    
    for j_idx, J_true in enumerate(J_values):
        ground_truth_model = NeuLVM(**model_kwargs, J=J_true)
        total_bins = ground_truth_model.a_max + int(trial_s / ground_truth_model.dt)
        
        for trial_id in range(n_trials):
            trial_seed = seed + 100_000 * j_idx + trial_id
            n_history, V0, I_syn0 = construct_async_initial_state(model=ground_truth_model, J=J_true, firing_rate_hz=async_rate_hz, seed=trial_seed)
            y_all, n_all = ground_truth_model.generate_microscopic_data(T=total_bins, initial_n_history=n_history, initial_V=V0, initial_I_syn=I_syn0, J=J_true)
            
            neuron_generator = torch.Generator(device=y_all.device)
            neuron_generator.manual_seed(trial_seed + 1)
            observed_idx = torch.randperm(int(ground_truth_model.N), generator=neuron_generator, device=y_all.device)[:q]
            y_obs_hist = y_all[observed_idx]
            
            fit_model = NeuLVM(**model_kwargs, J=J_true)
            fit = fit_model.baum_viterbi_fit(y_obs_hist=y_obs_hist, **fit_kwargs)
            
            results.append({
                "J_true": float(J_true),
                "J_hat": float(fit["J_hat"]),
                "trial_id": trial_id,
                "observed_idx": observed_idx.detach().cpu().numpy(),
            })
            
    return results

def dominant_population_frequency(spikes, dt, t_start=5.0, f_min=5.0, f_max=250.0):
    start_bin = int(round(t_start / dt))
    late_spikes = spikes[:, start_bin:]
    population_count = late_spikes.sum(axis=0)
    population_count = population_count - population_count.mean()
    
    frequency = np.fft.rfftfreq(len(population_count), d=dt)
    power = np.abs(np.fft.rfft(population_count)) ** 2
    frequency_mask = (frequency >= f_min) & (frequency <= f_max)
    peak_frequency = frequency[frequency_mask][np.argmax(power[frequency_mask])]
    mean_neuron_rate = late_spikes.mean() / dt
    
    return peak_frequency, mean_neuron_rate

def estimate_cluster_order_DE(spikes_window, dt, f_min=20.0, f_max=400.0):
    spikes_array = spikes_window.detach().cpu().numpy() if torch.is_tensor(spikes_window) else np.asarray(spikes_window)
    population_count = spikes_array.sum(axis=0)
    population_count = population_count - population_count.mean()
    
    frequency = np.fft.rfftfreq(population_count.size, d=dt)
    power = np.abs(np.fft.rfft(population_count)) ** 2
    valid_frequency = (frequency >= f_min) & (frequency <= f_max)
    
    if not np.any(valid_frequency):
        return 0, np.nan, np.nan
        
    population_frequency = frequency[valid_frequency][np.argmax(power[valid_frequency])]
    neuron_rate = spikes_array.mean() / dt
    cluster_order = int(max(1, round(population_frequency / neuron_rate))) if neuron_rate > 0.0 else 0
    
    return cluster_order, population_frequency, neuron_rate

def build_selected_trial_DE():
    model = NeuLVM(N=N_DE, dt=dt_DE, a_max=A_DE, J=J_true_DE, U_r=26.0, tau_mem=100e-3, theta=theta_DE, tau_syn=4e-3, delay=10e-3, refractory=0.0)
    n_history, V, I_syn = construct_async_initial_state(model=model, J=J_pre_DE, firing_rate_hz=20.0, seed=precondition_seed_DE)
    state = {"n_history": n_history, "V": V, "I_syn": I_syn}
    
    _, _, state = simulate_microscopic_segment(model=model, T=int(precondition_seconds_DE / dt_DE), state=state, J=J_pre_DE, store_spikes=False)
    _, _, state = simulate_microscopic_segment(model=model, T=int(validation_seconds_DE / dt_DE), state=state, J=J_pre_DE, store_spikes=False)
    spikes, population_count, _ = simulate_microscopic_segment(model=model, T=A_DE + T_DE, state=state, J=J_true_DE, store_spikes=True)
    
    return {
        "J_release": J_true_DE,
        "phase_offset_ms": 0.0,
        "early_cluster": 4,
        "late_cluster": 2,
        "spikes_transition": spikes.detach().cpu().clone(),
        "population_transition": population_count.detach().cpu().clone(),
    }

@torch.no_grad()
def simulate_free_multi_neulvm(model, y_obs_hist_by_pop, duration_seconds=10.0, q_per_pop=3, seed=17):
    device, dtype = model.J.device, model.J.dtype
    y_obs_hist_by_pop = y_obs_hist_by_pop.to(device=device, dtype=dtype)
    K, A, T = model.K_multi, model.a_max, int(round(duration_seconds / model.dt))
        
    state = model.initialize_states_multi(y_obs_hist_by_pop)
    init_A0, V_age, log_S, V_obs, observed_age, I_syn = state["init_A0"], state["V_age"], state["log_S"], state["V_obs"], state["observed_age"], state["I_syn"]
    
    Z_history = torch.zeros(K, A + T, dtype=dtype, device=device)
    Z_history[:, :A] = init_A0[:, None] * model.dt
    Z_sim = torch.zeros(K, T, dtype=dtype, device=device)
    sampled_spikes = torch.zeros(K, q_per_pop, T, dtype=dtype, device=device)
    
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    
    for t in range(T):
        if t > model.delay_bins_multi:
            delayed_index = t + A - model.delay_bins_multi - 1
            I_syn = model.update_synaptic_current_multi(I_syn, Z_history[:, delayed_index])
            
        input_total = model.J_multi.T @ I_syn
        Z_past = torch.flip(Z_history[:, t:t + A], dims=[1])
        Z_pred, V_age, log_S = model.mesoscopic_step_multi(Z_past, V_age, log_S, input_total)
        
        Z_std = torch.sqrt(Z_pred / model.N_pop)
        Z_next = torch.clamp(Z_pred + Z_std * torch.randn(K, dtype=dtype, device=device, generator=generator), min=0.0, max=1.0)
        Z_history[:, A + t], Z_sim[:, t] = Z_next, Z_next
        
        V_obs = V_obs + model.dt * ((model.U_r_multi[:, None] - V_obs) * model.alpha_mem_multi[:, None] + input_total[:, None])
        V_obs = torch.where(observed_age < model.refractory_multi, torch.zeros_like(V_obs), V_obs)
        lambda_obs = torch.where(V_obs == 0.0, torch.full_like(torch.exp(V_obs - model.theta_multi[:, None]), 1e-8), torch.exp(V_obs - model.theta_multi[:, None]))
        
        lambda_dt = lambda_obs * model.dt
        P_obs = torch.where(lambda_dt >= 0.01, -torch.expm1(-lambda_dt), lambda_dt)
        spikes_t = torch.rand(K, q_per_pop, dtype=dtype, device=device, generator=generator) < P_obs
        sampled_spikes[:, :, t] = spikes_t.to(dtype)
        
        observed_age = torch.where(spikes_t, torch.zeros_like(observed_age), observed_age + model.dt)
        V_obs = torch.where(spikes_t, torch.zeros_like(V_obs), V_obs)
        
    n_sim = Z_sim * model.N_pop[:, None]
    
    return {"Z_sim": Z_sim, "n_sim": n_sim, "sampled_spikes": sampled_spikes}

def plot_figure4abc_neulvm(n_star, n_hat, correlation, free_simulation, dt, smoothing_ms=100.0, output_path="figure4_neulvm_abc.png"):
    n_star_np, n_hat_np, n_sim_np = n_star.detach().cpu().numpy(), n_hat.detach().cpu().numpy(), free_simulation["n_sim"].detach().cpu().numpy()
    sampled_spikes_np = free_simulation["sampled_spikes"].detach().cpu().numpy()
    
    T_fit = min(n_star_np.shape[1], n_hat_np.shape[1])
    T_sim = n_sim_np.shape[1]
    time_fit, time_sim = np.arange(T_fit) * dt, np.arange(T_sim) * dt
    smoothing_bins = max(smoothing_ms * 1e-3 / dt, 1.0)
    n_sim_smooth = gaussian_filter1d(n_sim_np, sigma=smoothing_bins, axis=1, mode="reflect")
    
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.0), gridspec_kw={"width_ratios": [1.15, 1.15, 1.30]})
    
    axes[0].plot(time_fit, n_star_np[0, :T_fit], color="lightskyblue", linewidth=0.8, alpha=0.85)
    axes[0].plot(time_fit, n_star_np[1, :T_fit], color="moccasin", linewidth=0.8, alpha=0.85)
    axes[0].plot(time_fit, n_hat_np[0, :T_fit], color="tab:blue", linewidth=1.15, label="E1")
    axes[0].plot(time_fit, n_hat_np[1, :T_fit], color="tab:orange", linewidth=1.15, label="E2")
    axes[0].text(0.03, 0.93, rf"$r = {correlation:.2f}$", transform=axes[0].transAxes, fontsize=12)
    axes[0].set_title("A. Inferred\npopulation activity", fontweight="bold")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$n_t$")
    axes[0].set_xlim(0.0, time_fit[-1])
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(loc="upper right", frameon=False)
    
    axes[1].plot(time_sim, n_sim_np[0], color="tab:blue", linewidth=0.5, alpha=0.20)
    axes[1].plot(time_sim, n_sim_np[1], color="tab:orange", linewidth=0.5, alpha=0.20)
    axes[1].plot(time_sim, n_sim_smooth[0], color="tab:blue", linewidth=1.6, label="E1")
    axes[1].plot(time_sim, n_sim_smooth[1], color="tab:orange", linewidth=1.6, label="E2")
    axes[1].set_title("B. Free simulation\nof fitted neuLVM", fontweight="bold")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"$n_t$")
    axes[1].set_xlim(0.0, time_sim[-1])
    axes[1].set_ylim(bottom=0.0)
    axes[1].legend(loc="upper right", frameon=False)
    
    raster_spikes = sampled_spikes_np.reshape(-1, T_sim)
    population_colors = ["tab:blue", "tab:orange", "tab:red"]
    
    for neuron_index in range(raster_spikes.shape[0]):
        spike_times = time_sim[raster_spikes[neuron_index].astype(bool)]
        population_index = neuron_index // 3
        axes[2].vlines(spike_times, neuron_index + 0.10, neuron_index + 0.90, color=population_colors[population_index], linewidth=0.65)
        
    axes[2].set_title("C. Sampled spike trains\ncorresponding to B", fontweight="bold")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Neuron ID")
    axes[2].set_xlim(0.0, time_sim[-1])
    axes[2].set_ylim(0.0, raster_spikes.shape[0])
    axes[2].set_yticks(np.arange(9) + 0.5)
    axes[2].set_yticklabels(["E1-1", "E1-2", "E1-3", "E2-1", "E2-2", "E2-3", "I-1", "I-2", "I-3"])
    
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    
    return figure, axes