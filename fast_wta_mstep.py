import numpy as npw

### The methods here are seperated because they were directly adapted from the original implementation.  https://github.com/EPFL-LCN/neuLVM/tree/main

def firing_intensity(vmem, theta):
    rate = np.exp(vmem - theta)
    rate[vmem == 0.0] = 1e-8
    return rate


def v_last_fire_before(h, age, alpha_mem, refractory):
    voltage = h * (1.0 - np.exp(-age * alpha_mem))
    return np.where(age < refractory, 0.0, voltage)


def stationary_survival(age, h, alpha_mem, theta, refractory, dr=1e-3):
    if age == 0.0:
        return 0.0
    times = np.linspace(0.0, age, int(age / dr) + 1)
    voltage = v_last_fire_before(h, times, alpha_mem, refractory)
    rate = np.exp(voltage - theta)
    rate[voltage == 0.0] = 0.0
    return np.exp(-np.sum(rate) * dr)


def unpack_wta_parameters(x):
    x = np.asarray(x, dtype=np.float64)
    alpha_mem = x[:3, None]
    J_e1, J_e2, J_i = x[3:6]
    U_r = x[6:9, None]
    theta = x[9:12, None]
    J = np.array([
        [J_e1, 0.0, J_e1],
        [0.0, J_e2, J_e2],
        [-J_i, -J_i, -J_i],
    ])
    return alpha_mem, J, U_r, theta


def observed_spike_loss(x, args):
    M, N, dt, A, T, Z, init_A0, spikes, ref_bins, alpha_syn, epsilon, conmat, I_ext, delay = args
    alpha_mem, J, U_r, theta = unpack_wta_parameters(x)
    alpha_syn = np.asarray(alpha_syn, dtype=np.float64)[:, None]
    exp_syn = np.exp(-dt * alpha_syn)
    refractory = ref_bins * dt
    delay_bins = int(delay / dt)
    B = I_ext.shape[0]
    q = spikes.shape[-1]
    log_dt = np.log(dt)

    age = np.array([
        dt * np.argmax(spikes[b, :, :A, :][:, ::-1], axis=1)
        for b in range(B)
    ])

    h = U_r + (J.T @ init_A0[:, :, None]) / alpha_mem
    vmem = v_last_fire_before(h, age, alpha_mem, refractory)
    I_syn = init_A0[:, :, None].copy()
    Z = np.array(Z, copy=True)
    Z[:, :, :A] = init_A0[:, :, None] * dt

    log_p_spike = np.zeros((B, M, T, q))
    log_p_silent = np.zeros((B, M, T, q))

    for index in range(A, A + T):
        local_t = index - A
        if local_t > delay_bins:
            delayed = Z[:, :, index - delay_bins - 1:index - delay_bins] / dt
            I_syn = exp_syn * I_syn + (1.0 - exp_syn) * delayed

        input_total = J.T @ I_syn + epsilon * I_ext[:, :, local_t:local_t + 1]
        vmem = vmem + dt * (U_r - vmem) * alpha_mem + dt * input_total
        vmem[age < refractory] = 0.0

        rate = firing_intensity(vmem, theta)
        rate_dt = rate * dt
        probability = np.where(rate_dt >= 0.01, -np.expm1(-rate_dt), rate_dt)
        small = rate_dt < 0.01
        log_p_spike[:, :, local_t, :][small] = (vmem - theta + log_dt)[small]
        log_p_spike[:, :, local_t, :][~small] = np.log(probability[~small])
        log_p_silent[:, :, local_t, :] = -rate_dt

        age += dt
        fired = spikes[:, :, index, :] == 1.0
        age[fired] = 0.0
        vmem[fired] = 0.0

    loss = -np.mean(
        spikes[:, :, A:, :] * log_p_spike
        + (1.0 - spikes[:, :, A:, :]) * log_p_silent
    )
    return loss * q


def latent_activity_loss(x, args):
    M, N, dt, A, T, Z, init_A0, ref_bins, alpha_syn, epsilon, conmat, I_ext, delay = args
    alpha_mem, J, U_r, theta = unpack_wta_parameters(x)
    N = np.asarray(N, dtype=np.float64)
    alpha_syn = np.asarray(alpha_syn, dtype=np.float64)[:, None]
    exp_syn = np.exp(-dt * alpha_syn)
    refractory = ref_bins * dt
    delay_bins = int(delay / dt)
    B = I_ext.shape[0]

    age = np.linspace(0.0, A * dt, A + 1)[:-1]
    age_repeat = np.tile(age, (B, M, 1))
    h = U_r + (J.T @ init_A0[:, :, None]) / alpha_mem
    vmem = v_last_fire_before(h, age_repeat, alpha_mem, refractory)

    survival = np.array([
        [[
            stationary_survival(
                age_value,
                h[b, m, 0],
                alpha_mem[m, 0],
                theta[m, 0],
                refractory,
                dr=1e-3,
            )
            for age_value in age
        ] for m in range(M)]
        for b in range(B)
    ])

    log_survival = np.log(survival)
    I_syn = init_A0[:, :, None].copy()
    Z = np.array(Z, copy=True)
    Z[:, :, :A] = init_A0[:, :, None] * dt
    nll = np.zeros((B, M, T))
    log_2pi = 0.5 * np.log(2.0 * np.pi)

    for index in range(A, A + T):
        local_t = index - A
        if local_t > delay_bins:
            delayed = Z[:, :, index - delay_bins - 1:index - delay_bins] / dt
            I_syn = exp_syn * I_syn + (1.0 - exp_syn) * delayed

        input_total = J.T @ I_syn + epsilon * I_ext[:, :, local_t:local_t + 1]
        vmem = vmem + dt * (U_r - vmem) * alpha_mem + dt * input_total
        vmem[age_repeat < refractory] = 0.0

        rate = firing_intensity(vmem, theta)
        probability = rate * dt
        probability[probability >= 0.01] = -np.expm1(-probability[probability >= 0.01])

        survival_now = np.exp(log_survival)
        Z_past = Z[:, :, index - A:index][:, :, ::-1]
        mass = survival_now * Z_past
        variance_mass = (1.0 - survival_now) * mass
        Z_macro = np.sum(mass * probability, axis=-1)
        mass_error = 1.0 - np.sum(mass, axis=-1)

        denominator = np.sum(variance_mass, axis=-1)
        lambda_t = np.sum(variance_mass * probability, axis=-1) / denominator
        lambda_t[np.isnan(lambda_t)] = 1e5

        Z_pred = np.clip(Z_macro + lambda_t * mass_error, 0.0, 1.0)
        variance = Z_pred / N + 0.1 * dt / N
        nll[:, :, local_t] = (
            0.5 * (Z[:, :, index] - Z_pred) ** 2 / variance
            + 0.5 * np.log(variance)
            + log_2pi
        )

        vmem = np.concatenate((np.zeros((B, M, 1)), vmem), axis=-1)[:, :, :-1]
        log_survival = np.concatenate(
            (np.zeros((B, M, 1)), log_survival - rate * dt),
            axis=-1,
        )[:, :, :-1]

    return np.mean(nll)


def fast_loss_m_wta(
    x,
    args,
):
    return (
        observed_spike_loss(
            x,
            args,
        )
        + latent_activity_loss(
            x,
            args[:7]
            + args[8:14],
        )
    )
