import math
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from fast_wta_mstep import fast_loss_m_wta

class NeuLVM(nn.Module):
    def __init__(self, N=600, dt=1e-3, a_max=100, J=60.32, U_r=26.0, tau_mem=100e-3, theta=49.7, tau_syn=4e-3, delay=10e-3, refractory=0.0):
        super().__init__()
        self.N = float(N)
        self.dt = float(dt)
        self.a_max = int(a_max)
        self.U_r = float(U_r)
        self.tau_mem = float(tau_mem)
        self.theta = float(theta)
        self.tau_syn = float(tau_syn)
        self.delay = float(delay)
        self.ref_t = float(refractory)

        self.amem = 1.0 / self.tau_mem
        self.asyn = 1.0 / self.tau_syn
        self.delay_bins = int(self.delay / self.dt)
        self.exp_syn = math.exp(-self.dt * self.asyn)
        self.J = nn.Parameter(torch.tensor(float(J), dtype=torch.float64))

    def _firing_intensity(self, V):
        lam = torch.exp(V - self.theta)
        return torch.where(V == 0.0, torch.full_like(lam, 1e-8), lam)

    def _spike_probability(self, firing_intensity):
        lam_dt = firing_intensity * self.dt
        return torch.where(lam_dt >= 0.01, 1.0 - torch.exp(-lam_dt), lam_dt)

    def _V_lastfire_rbefore(self, h, age):
        V = h * (1.0 - torch.exp(-age * self.amem))
        return torch.where(age < self.ref_t, torch.zeros_like(V), V)

    def _S0(self, h, age_grid):
        values = []
        for k in range(self.a_max):
            if k == 0:
                values.append(torch.zeros((), dtype=h.dtype, device=h.device))
                continue

            times = torch.arange(k, dtype=h.dtype, device=h.device) * self.dt
            V = self._V_lastfire_rbefore(h, times)
            lam = torch.exp(V - self.theta)
            lam = torch.where(V == 0.0, torch.zeros_like(lam), lam)
            
            S = torch.exp(-torch.sum(lam) * self.dt)
            values.append(S)

        return torch.stack(values)

    @torch.no_grad()
    def generate_microscopic_data(self, T, initial_n_history, initial_V=None, initial_I_syn=None, J=None):
        device = self.J.device
        dtype = self.J.dtype

        J = self.J if J is None else torch.as_tensor(J, dtype=dtype, device=device)
        N_int = int(self.N)
        y = torch.zeros((N_int, T), dtype=dtype, device=device)
        n_buffer = torch.zeros(T + self.delay_bins, dtype=dtype, device=device)
        n_buffer[:self.delay_bins] = torch.as_tensor(initial_n_history, dtype=dtype, device=device)

        if initial_V is None:
            V = torch.full((N_int,), self.U_r, dtype=dtype, device=device)
        else:
            V = initial_V.detach().clone().to(device=device, dtype=dtype)

        if initial_I_syn is None:
            I_syn = torch.zeros((), dtype=dtype, device=device)
        else:
            I_syn = torch.as_tensor(initial_I_syn, dtype=dtype, device=device).clone()

        for t in range(T):
            n_delayed = n_buffer[t]
            I_syn = self.exp_syn * I_syn + (1.0 - self.exp_syn) * (n_delayed / self.N) / self.dt
            V = V + self.dt * (self.U_r - V) * self.amem + self.dt * J * I_syn
            
            lam = torch.exp(V - self.theta)
            p_fire = -torch.expm1(-lam * self.dt)
            spikes = torch.rand_like(p_fire) < p_fire

            y[:, t] = spikes.to(dtype)
            n_buffer[self.delay_bins + t] = spikes.sum()
            V[spikes] = 0.0

        return y, n_buffer[self.delay_bins:]

    def get_smoothed_Z(self, y_obs, sigma_ms=1.4):
        sigma_bins = (sigma_ms * 1e-3) / self.dt
        z_empirical = y_obs.detach().to(dtype=self.J.dtype).mean(dim=0).cpu().numpy()
        z_smoothed = gaussian_filter1d(z_empirical, sigma=sigma_bins, mode="reflect")
        return torch.as_tensor(z_smoothed, dtype=self.J.dtype, device=self.J.device)

    def _initialize_states(self, y_obs_hist):
        A = self.a_max
        init_A0 = y_obs_hist[:, :A].mean() / self.dt
        age_grid = torch.arange(A, dtype=y_obs_hist.dtype, device=y_obs_hist.device) * self.dt
        h = self.U_r + self.J * init_A0 / self.amem

        V_age = self._V_lastfire_rbefore(h, age_grid)
        S0 = self._S0(h, age_grid)
        logS = torch.log(S0)
        
        observed_age = torch.argmax(y_obs_hist[:, :A].flip(1), dim=1).to(y_obs_hist.dtype) * self.dt
        V_obs = self._V_lastfire_rbefore(h, observed_age)

        return init_A0, age_grid, V_age, logS, observed_age, V_obs

    def compute_loss(self, Z, y_obs_hist):
        A = self.a_max
        T = Z.numel()
        q, hist_T = y_obs_hist.shape
        y_obs = y_obs_hist[:, A:]

        init_A0, age_grid, V_age, logS, observed_age, V_obs = self._initialize_states(y_obs_hist)
        Z_hist = torch.cat([init_A0.expand(A) * self.dt, Z], dim=0)
        I_syn = init_A0
        loss_Z_terms = []
        loss_y_terms = []

        for t in range(T):
            if t > self.delay_bins:
                Z_delayed = Z_hist[t + A - self.delay_bins - 1]
                I_syn = self.exp_syn * I_syn + (1.0 - self.exp_syn) * Z_delayed / self.dt

            input_total = self.J * I_syn
            V_age = V_age + self.dt * (self.U_r - V_age) * self.amem + self.dt * input_total
            V_age = torch.where(age_grid < self.ref_t, torch.zeros_like(V_age), V_age)

            lambda_age = self._firing_intensity(V_age)
            P_age = self._spike_probability(lambda_age)
            S = torch.exp(logS)
            Z_past = Z_hist[t:t + A].flip(0)

            m = S * Z_past
            v = (1.0 - S) * m
            Z_macro = torch.sum(m * P_age)
            mess = 1.0 - torch.sum(m)

            numerator = torch.sum(v * P_age)
            denominator = torch.sum(v)
            denominator_safe = torch.where(denominator == 0.0, torch.ones_like(denominator), denominator)
            lambda_raw = numerator / denominator_safe
            
            lambda_t = torch.where(denominator == 0.0, torch.zeros_like(lambda_raw), lambda_raw)
            lambda_t = torch.where(torch.isnan(lambda_t), torch.zeros_like(lambda_t), lambda_t)
            
            Z_pred = torch.clamp(Z_macro + lambda_t * mess, min=0.0, max=1.0)
            variance = (Z_pred / self.N) + 0.1 * self.dt / self.N
            nll_Z = 0.5 * (Z[t] - Z_pred).square() / variance + 0.5 * torch.log(variance) + 0.5 * math.log(2.0 * 3.14)
            loss_Z_terms.append(nll_Z)

            V_obs = V_obs + self.dt * (self.U_r - V_obs) * self.amem + self.dt * input_total
            V_obs = torch.where(observed_age < self.ref_t, torch.zeros_like(V_obs), V_obs)

            lambda_obs = self._firing_intensity(V_obs)
            lambda_obs_dt = lambda_obs * self.dt
            P_obs = self._spike_probability(lambda_obs)

            log_p_spike_small = V_obs - self.theta + math.log(self.dt)
            P_obs_safe_for_log = torch.where(P_obs > 0.0, P_obs, torch.ones_like(P_obs))
            log_p_spike_exact = torch.log(P_obs_safe_for_log)
            log_p_spike = torch.where(lambda_obs_dt < 0.01, log_p_spike_small, log_p_spike_exact)
            log_p_silent = -lambda_obs_dt

            y_t = y_obs[:, t]
            log_likelihood_y = y_t * log_p_spike + (1.0 - y_t) * log_p_silent
            loss_y_terms.append(log_likelihood_y)

            spikes_obs = y_t.bool()
            observed_age = observed_age + self.dt
            observed_age = torch.where(spikes_obs, torch.zeros_like(observed_age), observed_age)
            V_obs = torch.where(spikes_obs, torch.zeros_like(V_obs), V_obs)

            V_age = torch.cat([torch.zeros(1, dtype=Z.dtype, device=Z.device), V_age[:-1]])
            logS = torch.cat([torch.zeros(1, dtype=Z.dtype, device=Z.device), (logS - lambda_age * self.dt)[:-1]])

        loss_Z = torch.stack(loss_Z_terms).mean()
        loss_y = -torch.stack(loss_y_terms).mean() * q
        total_loss = loss_Z + loss_y

        metrics = {
            "loss_Z": loss_Z.detach(),
            "loss_y": loss_y.detach(),
            "loss_total": total_loss.detach(),
        }

        return total_loss, metrics

    def e_step(self, y_obs_hist, Z_latent, optimizer, em_step, max_iter=200, patience=3, log_every=50, tracker=None):
        if tracker is None:
            tracker = {
                "best_loss_y": float("inf"),
                "best_loss_Z": float("inf"),
                "best_Z": Z_latent.detach().clone(),
                "best_em_step": -1,
            }

        non_improving_steps = 0
        gd_steps = 0
        old_requires_grad = self.J.requires_grad
        self.J.requires_grad_(False)

        try:
            for iteration in range(max_iter):
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = self.compute_loss(Z_latent, y_obs_hist)

                loss_y = float(metrics["loss_y"].item())
                loss_Z = float(metrics["loss_Z"].item())

                improved_both = loss_y < tracker["best_loss_y"] and loss_Z < tracker["best_loss_Z"]

                if improved_both:
                    tracker["best_loss_y"] = loss_y
                    tracker["best_loss_Z"] = loss_Z
                    tracker["best_Z"] = Z_latent.detach().clone()
                    tracker["best_em_step"] = em_step
                    non_improving_steps = 0
                else:
                    non_improving_steps += 1

                if iteration % log_every == 0:
                    print(f"E {iteration:03d} | EM={em_step:02d} | total={metrics['loss_total'].item():.8f} | loss_Z={loss_Z:.8f} | loss_y={loss_y:.8f} | Z=[{Z_latent.min().item():.6f}, {Z_latent.max().item():.6f}] | saved={improved_both}")

                loss.backward()

                with torch.no_grad():
                    Z_latent.grad.copy_(torch.where(torch.isnan(Z_latent.grad), torch.zeros_like(Z_latent.grad), Z_latent.grad))

                optimizer.step()

                with torch.no_grad():
                    Z_latent.clamp_(1e-5, 1.0)

                gd_steps = iteration + 1

                if non_improving_steps >= patience:
                    print(f"E-step stopped at EM={em_step}, GD={iteration}; no joint improvement for {patience} steps.")
                    break

        finally:
            self.J.requires_grad_(old_requires_grad)

        with torch.no_grad():
            Z_latent.copy_(tracker["best_Z"])

        E_improved = tracker["best_em_step"] == em_step and gd_steps > patience + 1
        result = {
            "improved": E_improved,
            "gd_steps": gd_steps,
            "saved_em_step": tracker["best_em_step"],
            "best_loss_y": tracker["best_loss_y"],
            "best_loss_Z": tracker["best_loss_Z"],
        }

        return Z_latent, tracker, result

    def _m_step_objective_J(self, J_value, Z_fixed, y_obs_hist):
        J_scalar = float(np.atleast_1d(J_value)[0])

        if not np.isfinite(J_scalar) or J_scalar <= 0.0:
            return 1e30

        with torch.no_grad():
            self.J.fill_(J_scalar)
            loss, _ = self.compute_loss(Z_fixed, y_obs_hist)

        value = float(loss.detach().cpu().item())
        return value if np.isfinite(value) else 1e30

    def m_step_J(self, Z_fixed, y_obs_hist, J_bounds=(1.0, 120.0), max_iter=200, ftol=2e-9, gtol=1e-5):
        J_start = float(self.J.detach().cpu().item())

        result = minimize(
            fun=self._m_step_objective_J,
            x0=np.array([J_start], dtype=np.float64),
            args=(Z_fixed.detach(), y_obs_hist),
            method="L-BFGS-B",
            bounds=[J_bounds],
            options={"maxiter": max_iter, "ftol": ftol, "gtol": gtol},
        )

        J_hat = float(result.x[0])

        with torch.no_grad():
            self.J.fill_(J_hat)

        M_improved = int(result.nit) > 1

        return {
            "J": J_hat,
            "loss": float(result.fun),
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "nit": int(result.nit),
            "improved": M_improved,
        }

    def baum_viterbi_fit(self, y_obs_hist, sigma_ms=1.4, J_init_range=(30.0, 90.0), J_bounds=(1.0, 120.0), n_initializations=1, max_em_steps=10, max_e_iter=200, e_patience=3, e_lr=1e-3, max_m_iter=200, ftol_m=2e-9, gtol_m=1e-5, seed=7):
        rng = np.random.default_rng(seed)
        y_obs_hist = y_obs_hist.to(device=self.J.device, dtype=self.J.dtype)
        A = self.a_max
        y_fit = y_obs_hist[:, A:]
        Z_base = self.get_smoothed_Z(y_fit, sigma_ms=sigma_ms)
        all_runs = []

        for init_id in range(n_initializations):
            J0 = float(rng.uniform(J_init_range[0], J_init_range[1]))
            with torch.no_grad():
                self.J.fill_(J0)

            Z_latent = nn.Parameter(Z_base.detach().clone().to(device=self.J.device, dtype=self.J.dtype))
            optimizer_E = optim.Adam([Z_latent], lr=e_lr)

            E_tracker = {
                "best_loss_y": float("inf"),
                "best_loss_Z": float("inf"),
                "best_Z": Z_latent.detach().clone(),
                "best_em_step": -1,
            }

            print(f"\n=== Initialization {init_id + 1}/{n_initializations} | J0={J0:.6f} mV ===")
            em_history = []

            for em_step in range(max_em_steps):
                m_result = self.m_step_J(
                    Z_fixed=Z_latent.detach(),
                    y_obs_hist=y_obs_hist,
                    J_bounds=J_bounds,
                    max_iter=max_m_iter,
                    ftol=ftol_m,
                    gtol=gtol_m,
                )

                Z_latent, E_tracker, e_result = self.e_step(
                    y_obs_hist=y_obs_hist,
                    Z_latent=Z_latent,
                    optimizer=optimizer_E,
                    em_step=em_step,
                    max_iter=max_e_iter,
                    patience=e_patience,
                    log_every=50,
                    tracker=E_tracker,
                )

                Z_current = Z_latent.detach().clone()

                with torch.no_grad():
                    total_loss, metrics = self.compute_loss(Z_current, y_obs_hist)

                total_value = float(total_loss.item())
                record = {
                    "em_step": em_step,
                    "J": float(self.J.item()),
                    "total_loss": total_value,
                    "loss_y": float(metrics["loss_y"].item()),
                    "loss_Z": float(metrics["loss_Z"].item()),
                    "m_step": m_result,
                    "e_step": e_result,
                }
                em_history.append(record)

                print(f"EM {em_step:02d} | J={record['J']:.6f} | total={record['total_loss']:.8f} | loss_Z={record['loss_Z']:.8f} | loss_y={record['loss_y']:.8f} | M_improved={m_result['improved']} | E_improved={e_result['improved']}")

                if not (m_result["improved"] and e_result["improved"]):
                    print("Stopping Baum-Viterbi: M-step or E-step did not improve.")
                    break

            all_runs.append({
                "J": float(self.J.detach().cpu().item()),
                "Z": Z_latent.detach().clone(),
                "history": em_history,
                "final_loss": em_history[-1]["total_loss"],
                "J0": J0,
            })

        best_run = min(all_runs, key=lambda run: run["final_loss"])

        with torch.no_grad():
            self.J.fill_(best_run["J"])

        return {
            "J_hat": best_run["J"],
            "Z_hat": best_run["Z"],
            "final_loss": best_run["final_loss"],
            "best_history": best_run["history"],
            "all_runs": all_runs,
        }

    def _multi_tensor(self, value):
        return torch.as_tensor(value, dtype=self.J.dtype, device=self.J.device)

    def configure_multi_population(self, N_pop, J, U_r, tau_mem, theta, tau_syn, delay=0.0, refractory=4e-3):
        N_pop = self._multi_tensor(N_pop).flatten()
        J = self._multi_tensor(J)
        U_r = self._multi_tensor(U_r).flatten()
        tau_mem = self._multi_tensor(tau_mem).flatten()
        theta = self._multi_tensor(theta).flatten()
        tau_syn = self._multi_tensor(tau_syn).flatten()
        K = int(N_pop.numel())

        self.K_multi = K
        self.N_pop = N_pop
        self.delay_multi = float(delay)
        self.refractory_multi = float(refractory)
        self.delay_bins_multi = int(round(self.delay_multi / self.dt))

        self.alpha_mem_multi = nn.Parameter(1.0 / tau_mem)
        self.alpha_syn_multi = nn.Parameter(1.0 / tau_syn)
        self.J_multi = nn.Parameter(J.clone())
        self.U_r_multi = nn.Parameter(U_r.clone())
        self.theta_multi = nn.Parameter(theta.clone())

        self._multi_reference = {
            "alpha_mem": self.alpha_mem_multi.detach().clone(),
            "J_scale": torch.stack([J[0, 0], J[1, 1], -J[2, 0]]).detach().clone(),
            "U_r": U_r.detach().clone(),
            "theta": theta.detach().clone(),
        }

    def get_smoothed_Z_multi(self, y_obs_by_pop, sigma_ms=400.0):
        y_obs_by_pop = y_obs_by_pop.to(device=self.J.device, dtype=self.J.dtype)

        sigma_bins = sigma_ms * 1e-3 / self.dt
        Z_smoothed = gaussian_filter1d(y_obs_by_pop.detach().mean(dim=1).cpu().numpy(), sigma=sigma_bins, axis=1, mode="reflect")
        return torch.as_tensor(Z_smoothed, dtype=self.J.dtype, device=self.J.device)

    def _multi_voltage_from_age(self, h, age):
        voltage = h[:, None] * (1.0 - torch.exp(-age[None, :] * self.alpha_mem_multi[:, None]))
        return torch.where(age[None, :] < self.refractory_multi, torch.zeros_like(voltage), voltage)

    def initialize_states_multi(self, y_obs_hist_by_pop):
        y_obs_hist_by_pop = y_obs_hist_by_pop.to(device=self.J.device, dtype=self.J.dtype)
        K, _, history_bins = y_obs_hist_by_pop.shape

        A = self.a_max
        history = y_obs_hist_by_pop[:, :, :A]
        init_A0 = history.mean(dim=(1, 2)) / self.dt
        age_grid = torch.arange(A, dtype=self.J.dtype, device=self.J.device) * self.dt
        h = self.U_r_multi + (self.J_multi.T @ init_A0) / self.alpha_mem_multi
        V_age = self._multi_voltage_from_age(h, age_grid)
        
        survival_dt = 1e-3
        log_S_parts = [torch.full((K,), -torch.inf, dtype=self.J.dtype, device=self.J.device)]

        for age_bin in range(1, A):
            age_seconds = age_bin * self.dt
            n_survival_points = int(round(age_seconds / survival_dt)) + 1
            survival_times = torch.linspace(0.0, age_seconds, n_survival_points, dtype=self.J.dtype, device=self.J.device)
            V_survival = self._multi_voltage_from_age(h, survival_times)
            lambda_survival = torch.exp(V_survival - self.theta_multi[:, None])
            lambda_survival = torch.where(V_survival == 0.0, torch.zeros_like(lambda_survival), lambda_survival)
            log_S_parts.append(-torch.sum(lambda_survival * survival_dt, dim=1))

        log_S = torch.stack(log_S_parts, dim=1)
        observed_age = torch.argmax(torch.flip(history, dims=[2]), dim=2).to(self.J.dtype) * self.dt
        V_obs = h[:, None] * (1.0 - torch.exp(-observed_age * self.alpha_mem_multi[:, None]))
        V_obs = torch.where(observed_age < self.refractory_multi, torch.zeros_like(V_obs), V_obs)

        return {
            "init_A0": init_A0,
            "age_grid": age_grid,
            "V_age": V_age,
            "log_S": log_S,
            "observed_age": observed_age,
            "V_obs": V_obs,
            "I_syn": init_A0.clone(),
        }

    def update_synaptic_current_multi(self, I_syn, Z_delayed):
        exp_syn = torch.exp(-self.dt * self.alpha_syn_multi)
        return exp_syn * I_syn + (1.0 - exp_syn) * Z_delayed / self.dt

    def mesoscopic_step_multi(self, Z_past, V_age, log_S, input_total):
        age_grid = torch.arange(self.a_max, dtype=self.J.dtype, device=self.J.device) * self.dt
        V_age = V_age + self.dt * ((self.U_r_multi[:, None] - V_age) * self.alpha_mem_multi[:, None] + input_total[:, None])
        V_age = torch.where(age_grid[None, :] < self.refractory_multi, torch.zeros_like(V_age), V_age)

        lambda_age = torch.exp(V_age - self.theta_multi[:, None])
        lambda_age = torch.where(V_age == 0.0, torch.full_like(lambda_age, 1e-8), lambda_age)

        P_age = self.dt * lambda_age
        P_age = torch.where(P_age >= 0.01, -torch.expm1(-P_age), P_age)

        S = torch.exp(log_S)
        m = S * Z_past
        v = (1.0 - S) * m
        Z_macro = torch.sum(m * P_age, dim=1)
        mass_error = 1.0 - torch.sum(m, dim=1)

        denominator = torch.sum(v, dim=1)
        lambda_t = torch.sum(v * P_age, dim=1) / denominator.clamp_min(1e-12)
        lambda_t = torch.where(denominator > 0.0, lambda_t, torch.zeros_like(lambda_t))

        Z_pred = torch.clamp(Z_macro + lambda_t * mass_error, min=0.0, max=1.0)
        V_age_next = torch.cat([torch.zeros(self.K_multi, 1, dtype=self.J.dtype, device=self.J.device), V_age[:, :-1]], dim=1)
        log_S_next = torch.cat([torch.zeros(self.K_multi, 1, dtype=self.J.dtype, device=self.J.device), log_S[:, :-1] - lambda_age[:, :-1] * self.dt], dim=1)

        return Z_pred, V_age_next, log_S_next

    def observed_spike_nll_multi(self, y_t, V_obs, observed_age, input_total):
        V_obs = V_obs + self.dt * ((self.U_r_multi[:, None] - V_obs) * self.alpha_mem_multi[:, None] + input_total[:, None])
        V_obs = torch.where(observed_age < self.refractory_multi, torch.zeros_like(V_obs), V_obs)

        lambda_obs = torch.exp(V_obs - self.theta_multi[:, None])
        lambda_obs = torch.where(V_obs == 0.0, torch.full_like(lambda_obs, 1e-8), lambda_obs)

        lambda_dt = lambda_obs * self.dt
        P_obs = torch.where(lambda_dt >= 0.01, -torch.expm1(-lambda_dt), lambda_dt)

        log_p_spike = torch.where(lambda_dt < 0.01, V_obs - self.theta_multi[:, None] + math.log(self.dt), torch.log(P_obs.clamp_min(1e-12)))
        log_p_silent = -lambda_dt
        log_likelihood = y_t * log_p_spike + (1.0 - y_t) * log_p_silent

        spikes = y_t.bool()
        observed_age = observed_age + self.dt
        observed_age = torch.where(spikes, torch.zeros_like(observed_age), observed_age)
        V_obs = torch.where(spikes, torch.zeros_like(V_obs), V_obs)

        return -log_likelihood.mean(), V_obs, observed_age

    def compute_loss_multi(self, Z, y_obs_hist_by_pop, I_ext=None):
        y_obs_hist_by_pop = y_obs_hist_by_pop.to(device=self.J.device, dtype=self.J.dtype)
        Z = Z.to(device=self.J.device, dtype=self.J.dtype)

        K, T = Z.shape
        A = self.a_max

        if I_ext is None:
            I_ext = torch.zeros(K, T, dtype=self.J.dtype, device=self.J.device)
        else:
            I_ext = I_ext.to(device=self.J.device, dtype=self.J.dtype)

        state = self.initialize_states_multi(y_obs_hist_by_pop)
        Z_history = torch.cat([state["init_A0"][:, None].expand(K, A) * self.dt, Z], dim=1)

        V_age, log_S, V_obs = state["V_age"], state["log_S"], state["V_obs"]
        observed_age, I_syn = state["observed_age"], state["I_syn"]
        y_obs = y_obs_hist_by_pop[:, :, A:]

        loss_Z_terms, loss_y_terms = [], []

        for t in range(T):
            if t >= self.delay_bins_multi:
                delayed_index = t + A - self.delay_bins_multi - 1
                I_syn = self.update_synaptic_current_multi(I_syn, Z_history[:, delayed_index])

            input_total = self.J_multi.T @ I_syn + I_ext[:, t]
            Z_past = torch.flip(Z_history[:, t:t + A], dims=[1])
            
            Z_pred, V_age, log_S = self.mesoscopic_step_multi(Z_past, V_age, log_S, input_total)

            variance = (Z_pred / self.N_pop) + 0.1 * self.dt / self.N_pop
            nll_Z = 0.5 * (Z[:, t] - Z_pred).square() / variance + 0.5 * torch.log(variance) + 0.5 * math.log(2.0 * math.pi)
            loss_Z_terms.append(nll_Z.mean())

            nll_y, V_obs, observed_age = self.observed_spike_nll_multi(y_obs[:, :, t], V_obs, observed_age, input_total)
            loss_y_terms.append(nll_y)

        loss_Z = torch.stack(loss_Z_terms).mean()
        q_per_pop = y_obs_hist_by_pop.shape[1]
        loss_y = q_per_pop * torch.stack(loss_y_terms).mean()
        loss_total = loss_Z + loss_y
        
        metrics = {"loss_Z": loss_Z.detach(), "loss_y": loss_y.detach(), "loss_total": loss_total.detach()}
        return loss_total, metrics

    def estep_multi(self, y_obs_hist_by_pop, Z_latent, optimizer, em_step, max_iter=200, patience=3, I_ext=None, tracker=None):
        parameters = [self.alpha_mem_multi, self.alpha_syn_multi, self.J_multi, self.U_r_multi, self.theta_multi]
        requires_grad = [parameter.requires_grad for parameter in parameters]

        for parameter in parameters:
            parameter.requires_grad_(False)

        if tracker is None:
            tracker = {"best_loss_y": float("inf"), "best_loss_Z": float("inf"), "best_Z": Z_latent.detach().clone(), "best_em_step": -1}

        non_improving = 0
        gd_steps = 0

        try:
            for _ in range(max_iter):
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = self.compute_loss_multi(Z_latent, y_obs_hist_by_pop, I_ext=I_ext)
                
                loss_y = float(metrics["loss_y"].item())
                loss_Z = float(metrics["loss_Z"].item())
                improved_both = loss_y < tracker["best_loss_y"] and loss_Z < tracker["best_loss_Z"]

                if improved_both:
                    tracker["best_loss_y"] = loss_y
                    tracker["best_loss_Z"] = loss_Z
                    tracker["best_Z"] = Z_latent.detach().clone()
                    tracker["best_em_step"] = em_step
                    non_improving = 0
                else:
                    non_improving += 1

                loss.backward()

                with torch.no_grad():
                    if Z_latent.grad is not None:
                        Z_latent.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

                optimizer.step()

                with torch.no_grad():
                    Z_latent.clamp_(1e-5, 1.0)

                gd_steps += 1
                if non_improving >= patience:
                    break
        finally:
            for parameter, value in zip(parameters, requires_grad):
                parameter.requires_grad_(value)

        with torch.no_grad():
            Z_latent.copy_(tracker["best_Z"])

        E_improved = tracker["best_em_step"] == em_step and gd_steps > patience + 1
        result = {
            "improved": E_improved,
            "gd_steps": gd_steps,
            "saved_em_step": tracker["best_em_step"],
            "best_loss_y": tracker["best_loss_y"],
            "best_loss_Z": tracker["best_loss_Z"],
        }
        return Z_latent, tracker, result

    def _multi_parameter_vector(self):
        J_scale = torch.stack([self.J_multi[0, 0], self.J_multi[1, 1], -self.J_multi[2, 0]])
        return torch.cat([self.alpha_mem_multi.detach(), J_scale.detach(), self.U_r_multi.detach(), self.theta_multi.detach()]).cpu().numpy()

    def _multi_set_parameter_vector(self, x):
        x = np.asarray(x, dtype=np.float64)

        alpha_mem = x[:3]
        J_e1, J_e2, J_i = x[3:6]
        U_r = x[6:9]
        theta = x[9:12]

        J = np.array([[J_e1, 0.0, J_e1], [0.0, J_e2, J_e2], [-J_i, -J_i, -J_i]])

        with torch.no_grad():
            self.alpha_mem_multi.copy_(self._multi_tensor(alpha_mem))
            self.J_multi.copy_(self._multi_tensor(J))
            self.U_r_multi.copy_(self._multi_tensor(U_r))
            self.theta_multi.copy_(self._multi_tensor(theta))

    def _multi_mstep_objective(self, x, Z_fixed, y_obs_hist_by_pop, I_ext):
        if not np.all(np.isfinite(x)):
            return 1e30

        self._multi_set_parameter_vector(x)

        with torch.no_grad():
            loss, _ = self.compute_loss_multi(Z_fixed, y_obs_hist_by_pop, I_ext=I_ext)

        value = float(loss.detach().cpu().item())
        return value if np.isfinite(value) else 1e30

    def mstep_multi(self, Z_fixed, y_obs_hist_by_pop, I_ext=None, max_iter=200, ftol=2e-9, gtol=1e-5, lower_scale=0.4, upper_scale=2.0):
        y_obs_hist_by_pop = y_obs_hist_by_pop.to(device=self.J.device, dtype=self.J.dtype)
        Z_fixed = Z_fixed.to(device=self.J.device, dtype=self.J.dtype)

        K, A, T = self.K_multi, self.a_max, Z_fixed.shape[1]
        state = self.initialize_states_multi(y_obs_hist_by_pop)

        init_A0_np = state["init_A0"].detach().cpu().numpy()
        Z_fixed_np = Z_fixed.detach().cpu().numpy()
        Z_history_np = np.concatenate([np.repeat((init_A0_np[:, None] * self.dt), A, axis=1), Z_fixed_np], axis=1)[None, ...]
        sampled_hist_np = np.transpose(y_obs_hist_by_pop.detach().cpu().numpy(), (0, 2, 1))[None, ...]

        if I_ext is None:
            I_ext_np = np.zeros((1, K, T), dtype=np.float64)
        else:
            I_ext_np = (I_ext.detach().cpu().numpy())[None, ...]

        x0 = self._multi_parameter_vector()
        reference = torch.cat([self._multi_reference["alpha_mem"], self._multi_reference["J_scale"], self._multi_reference["U_r"], self._multi_reference["theta"]]).cpu().numpy()
        bounds = [(float(lower_scale * value), float(upper_scale * value)) for value in reference]

        mstep_args = (
            K, self.N_pop.detach().cpu().numpy(), self.dt, A, T, Z_history_np, init_A0_np[None, ...],
            sampled_hist_np, int(self.refractory_multi / self.dt), self.alpha_syn_multi.detach().cpu().numpy(),
            0.0, np.eye(K, dtype=np.float64), I_ext_np, self.delay_multi,
        )

        result = minimize(
            fun=fast_loss_m_wta,
            x0=x0,
            args=(mstep_args,),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": ftol, "gtol": gtol},
        )

        self._multi_set_parameter_vector(result.x)

        return {
            "x": result.x,
            "loss": float(result.fun),
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "nit": int(result.nit),
            "improved": int(result.nit) > 1,
        }

    def baum_viterbi_fit_multi(self, y_obs_hist_by_pop, I_ext=None, sigma_ms=400.0, n_initializations=5, max_em_steps=10, max_e_iter=200, e_patience=3, e_lr=1e-3, max_m_iter=200, ftol_m=2e-9, gtol_m=1e-5, seed=7):

        y_obs_hist_by_pop = y_obs_hist_by_pop.to(device=self.J.device, dtype=self.J.dtype)
        if I_ext is not None:
            I_ext = I_ext.to(device=self.J.device, dtype=self.J.dtype)

        A = self.a_max
        Z_base = self.get_smoothed_Z_multi(y_obs_hist_by_pop[:, :, A:], sigma_ms=sigma_ms)
        rng = np.random.default_rng(seed)
        reference = torch.cat([self._multi_reference["alpha_mem"], self._multi_reference["J_scale"], self._multi_reference["U_r"], self._multi_reference["theta"]]).cpu().numpy()
        all_runs = []

        for initialization_index in range(n_initializations):
            x0 = rng.uniform(0.4 * reference, 2.0 * reference)
            self._multi_set_parameter_vector(x0)
            Z_latent = nn.Parameter(Z_base.detach().clone())
            optimizer = optim.Adam([Z_latent], lr=e_lr)

            E_tracker = {"best_loss_y": float("inf"), "best_loss_Z": float("inf"), "best_Z": Z_latent.detach().clone(), "best_em_step": -1}
            history = []

            for em_step in range(max_em_steps):
                m_result = self.mstep_multi(Z_fixed=Z_latent, y_obs_hist_by_pop=y_obs_hist_by_pop, I_ext=I_ext, max_iter=max_m_iter, ftol=ftol_m, gtol=gtol_m)
                Z_latent, E_tracker, e_result = self.estep_multi(y_obs_hist_by_pop=y_obs_hist_by_pop, Z_latent=Z_latent, optimizer=optimizer, em_step=em_step, max_iter=max_e_iter, patience=e_patience, I_ext=I_ext, tracker=E_tracker)

                with torch.no_grad():
                    total_loss, metrics = self.compute_loss_multi(Z_latent, y_obs_hist_by_pop, I_ext=I_ext)

                history.append({
                    "initialization": initialization_index,
                    "em_step": em_step,
                    "loss_total": float(total_loss.item()),
                    "loss_Z": float(metrics["loss_Z"].item()),
                    "loss_y": float(metrics["loss_y"].item()),
                    "mstep": m_result,
                    "estep": e_result,
                })

                if not (m_result["improved"] and e_result["improved"]):
                    break

            all_runs.append({
                "Z": Z_latent.detach().clone(),
                "J": self.J_multi.detach().clone(),
                "alpha_mem": self.alpha_mem_multi.detach().clone(),
                "U_r": self.U_r_multi.detach().clone(),
                "theta": self.theta_multi.detach().clone(),
                "history": history,
                "final_loss": history[-1]["loss_total"],
                "x0": x0.copy(),
            })

        best_run = min(all_runs, key=lambda run: run["final_loss"])

        with torch.no_grad():
            self.J_multi.copy_(best_run["J"])
            self.alpha_mem_multi.copy_(best_run["alpha_mem"])
            self.U_r_multi.copy_(best_run["U_r"])
            self.theta_multi.copy_(best_run["theta"])

        return {
            "Z_hat": best_run["Z"],
            "J_hat": best_run["J"],
            "tau_mem_hat": 1.0 / best_run["alpha_mem"],
            "U_r_hat": best_run["U_r"],
            "theta_hat": best_run["theta"],
            "final_loss": best_run["final_loss"],
            "best_history": best_run["history"],
            "all_runs": all_runs,
        }