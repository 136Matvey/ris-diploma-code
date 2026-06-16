import numpy as np
import matplotlib.pyplot as plt
import math
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScenarioProfile:
    name: str
    file_prefix: str
    interference_position: np.ndarray
    fixed_p_tx_dbm: float
    fixed_p_int_dbm: float
    power_sweep_dbm_values: np.ndarray
    interference_sweep_dbm_values: np.ndarray


class SystemConfig:
    def __init__(self):

        self.bs_position = np.array([0.0, 0.0, 3.0])
        self.ris_center_position = np.array([3.0, 0.0, 2.5])
        self.user_position = np.array([6.0, 1.0, 1.5])


        self.interference_position_baseline = np.array([15.0, -8.0, 2.0])
        self.interference_position_stress = np.array([3.0, -0.7, 2.5])

        self.carrier_frequency_hz = 28e9
        self.bandwidth_hz = 100e6
        self.speed_of_light = 3e8
        self.wavelength = self.speed_of_light / self.carrier_frequency_hz
        self.element_spacing = self.wavelength / 2


        self.passive_reflection_loss_db = -1.0
        self.reflection_amplitude = 10 ** (self.passive_reflection_loss_db / 20)
        if self.reflection_amplitude > 1.0:
            raise ValueError(
                "Для пассивной RIS reflection_amplitude должен быть <= 1. "
                "Значение > 1 соответствует активной RIS."
            )

        self.allowed_phases = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])


        self.noise_psd_dbm_per_hz = -174.0
        self.noise_figure_db = 7.0
        self.noise_power_dbm = (
            self.noise_psd_dbm_per_hz
            + 10 * np.log10(self.bandwidth_hz)
            + self.noise_figure_db
        )
        self.noise_power_w = self.dbm_to_w(self.noise_power_dbm)


        self.monte_carlo_runs = 20
        self.channel_random_phase_std = 0.08
        self.random_seed = 42


        self.power_sweep_dbm_values = np.arange(-10, 41, 5)
        self.baseline_interference_sweep_dbm_values = np.array([-10, 0, 10, 20, 30])
        self.stress_interference_sweep_dbm_values = np.array([-10, 0, 10, 20, 30, 35, 40, 45])


        self.baseline_fixed_p_tx_dbm = 20.0
        self.baseline_fixed_p_int_dbm = 10.0
        self.stress_fixed_p_tx_dbm = 30.0
        self.stress_fixed_p_int_dbm = 35.0


        self.gradient_iterations = 80
        self.gradient_step = 0.20
        self.gradient_epsilon = 1e-30


        self.pso_particles = 50
        self.pso_iterations = 120
        self.pso_w = 0.7
        self.pso_c1 = 1.5
        self.pso_c2 = 1.5

        self.coordinate_descent_sweeps = 3


        self.save_figures = False
        self.figures_dir = "ris_combined_figures"

    @staticmethod
    def dbm_to_w(power_dbm):
        return 10 ** ((power_dbm - 30) / 10)

    def make_profiles(self):
        return [
            ScenarioProfile(
                name="Базовый режим",
                file_prefix="baseline",
                interference_position=self.interference_position_baseline,
                fixed_p_tx_dbm=self.baseline_fixed_p_tx_dbm,
                fixed_p_int_dbm=self.baseline_fixed_p_int_dbm,
                power_sweep_dbm_values=self.power_sweep_dbm_values,
                interference_sweep_dbm_values=self.baseline_interference_sweep_dbm_values,
            ),
            ScenarioProfile(
                name="Жёсткий режим помехи",
                file_prefix="stress",
                interference_position=self.interference_position_stress,
                fixed_p_tx_dbm=self.stress_fixed_p_tx_dbm,
                fixed_p_int_dbm=self.stress_fixed_p_int_dbm,
                power_sweep_dbm_values=self.power_sweep_dbm_values,
                interference_sweep_dbm_values=self.stress_interference_sweep_dbm_values,
            ),
        ]


def quantize_phases_2bit(phases, allowed_phases):
    phases = np.mod(phases, 2 * np.pi)
    phase_difference = np.abs(
        np.angle(np.exp(1j * (phases[:, None] - allowed_phases[None, :])))
    )
    nearest_indices = np.argmin(phase_difference, axis=1)
    return allowed_phases[nearest_indices]


def signal_objective_one(cascaded_desired, phases, reflection_amplitude=1.0):
    theta = reflection_amplitude * np.exp(1j * phases)
    h_desired = np.sum(cascaded_desired * theta)
    return np.abs(h_desired) ** 2


def signal_objective_many(cascaded_desired, positions, reflection_amplitude=1.0):
    theta = reflection_amplitude * np.exp(1j * positions)
    h_desired_particles = np.sum(cascaded_desired[None, :] * theta, axis=1)
    return np.abs(h_desired_particles) ** 2


def sinr_objective_one(
    cascaded_desired,
    cascaded_interference,
    phases,
    p_tx_w=1.0,
    p_int_w=0.0,
    noise_power_w=0.0,
    reflection_amplitude=1.0,
):
    if cascaded_interference is None:
        return signal_objective_one(cascaded_desired, phases, reflection_amplitude)

    theta = reflection_amplitude * np.exp(1j * phases)
    h_desired = np.sum(cascaded_desired * theta)
    h_interference = np.sum(cascaded_interference * theta)

    signal_power_w = p_tx_w * np.abs(h_desired) ** 2
    interference_power_w = p_int_w * np.abs(h_interference) ** 2
    return signal_power_w / (interference_power_w + noise_power_w + 1e-300)


def sinr_objective_many(
    cascaded_desired,
    cascaded_interference,
    positions,
    p_tx_w=1.0,
    p_int_w=0.0,
    noise_power_w=0.0,
    reflection_amplitude=1.0,
):
    if cascaded_interference is None:
        return signal_objective_many(cascaded_desired, positions, reflection_amplitude)

    theta = reflection_amplitude * np.exp(1j * positions)
    h_desired_particles = np.sum(cascaded_desired[None, :] * theta, axis=1)
    h_interference_particles = np.sum(cascaded_interference[None, :] * theta, axis=1)

    signal_power_w = p_tx_w * np.abs(h_desired_particles) ** 2
    interference_power_w = p_int_w * np.abs(h_interference_particles) ** 2
    return signal_power_w / (interference_power_w + noise_power_w + 1e-300)


class RISArray:
    def __init__(self, config, nx_elements, ny_elements):
        self.config = config
        self.nx_elements = nx_elements
        self.ny_elements = ny_elements
        self.num_elements = nx_elements * ny_elements
        self.positions = self._create_positions()

    def _create_positions(self):
        d = self.config.element_spacing
        center = self.config.ris_center_position
        y_indices = np.arange(self.nx_elements) - (self.nx_elements - 1) / 2
        z_indices = np.arange(self.ny_elements) - (self.ny_elements - 1) / 2

        positions = []
        for iy in y_indices:
            for iz in z_indices:
                positions.append(np.array([center[0], center[1] + iy * d, center[2] + iz * d]))
        return np.array(positions)


class ChannelModel:
    def __init__(self, config):
        self.config = config

    def fspl_linear(self, distance_m):
        d = np.maximum(distance_m, 1e-12)
        return (
            self.config.speed_of_light
            / (4 * np.pi * self.config.carrier_frequency_hz * d)
        ) ** 2

    def los_channel_from_point_to_array(self, tx_position, rx_array_positions):
        distances = np.linalg.norm(rx_array_positions - tx_position, axis=1)
        path_loss = self.fspl_linear(distances)
        amplitude = np.sqrt(path_loss)

        deterministic_phase = np.exp(-1j * 2 * np.pi * distances / self.config.wavelength)
        random_phase = np.random.normal(
            loc=0.0,
            scale=self.config.channel_random_phase_std,
            size=len(distances),
        )
        return amplitude * deterministic_phase * np.exp(1j * random_phase)

    def generate_channels(self, ris_array, interference_position):
        g_bs_ris = self.los_channel_from_point_to_array(self.config.bs_position, ris_array.positions)
        h_ris_user = self.los_channel_from_point_to_array(self.config.user_position, ris_array.positions)
        g_int_ris = self.los_channel_from_point_to_array(interference_position, ris_array.positions)
        return g_bs_ris, h_ris_user, g_int_ris


class PhaseQuantizer2Bit:
    def __init__(self, config):
        self.allowed_phases = config.allowed_phases

    def quantize(self, phases):
        return quantize_phases_2bit(phases, self.allowed_phases)

    def phases_to_indices(self, phases):
        phases = np.mod(phases, 2 * np.pi)
        phase_difference = np.abs(
            np.angle(np.exp(1j * (phases[:, None] - self.allowed_phases[None, :])))
        )
        return np.argmin(phase_difference, axis=1)

    def indices_to_phases(self, indices):
        return self.allowed_phases[np.asarray(indices, dtype=int)]


class RISPhaseAlgorithm:
    def __init__(self, config, quantizer, name):
        self.config = config
        self.quantizer = quantizer
        self.name = name

    def _objective_parameters(self, p_tx_w, p_int_w, noise_power_w):
        if p_tx_w is None:
            p_tx_w = 1.0
        if p_int_w is None:
            p_int_w = 0.0
        if noise_power_w is None:
            noise_power_w = self.config.noise_power_w
        return p_tx_w, p_int_w, noise_power_w

    def optimize_phases(
        self,
        cascaded_desired,
        cascaded_interference=None,
        p_tx_w=None,
        p_int_w=None,
        noise_power_w=None,
    ):
        raise NotImplementedError


class FixedPhases2Bit(RISPhaseAlgorithm):
    def __init__(self, config, quantizer):
        super().__init__(config, quantizer, "Fixed phases 2-bit")

    def optimize_phases(self, cascaded_desired, **kwargs):
        return np.zeros(len(cascaded_desired))


class RandomPhases2Bit(RISPhaseAlgorithm):
    def __init__(self, config, quantizer):
        super().__init__(config, quantizer, "Random phases 2-bit")

    def optimize_phases(self, cascaded_desired, **kwargs):
        indices = np.random.randint(0, 4, size=len(cascaded_desired))
        return self.quantizer.indices_to_phases(indices)


class PhaseAlignment2Bit(RISPhaseAlgorithm):


    def __init__(self, config, quantizer):
        super().__init__(config, quantizer, "Phase alignment 2-bit")

    def continuous_solution(self, cascaded_desired):
        return np.mod(-np.angle(cascaded_desired), 2 * np.pi)

    def optimize_phases(self, cascaded_desired, **kwargs):
        return self.quantizer.quantize(self.continuous_solution(cascaded_desired))


class GradientAscent2Bit(RISPhaseAlgorithm):
    def __init__(self, config, quantizer):
        super().__init__(config, quantizer, "Gradient ascent SINR-aware 2-bit")

    def _signal_gradient(self, cascaded_desired, phases):
        theta = self.config.reflection_amplitude * np.exp(1j * phases)
        terms = cascaded_desired * theta
        total_signal = np.sum(terms)
        return -2.0 * np.imag(terms * np.conj(total_signal))

    def _sinr_gradient(self, cascaded_desired, cascaded_interference, phases, p_tx_w, p_int_w, noise_power_w):
        theta = self.config.reflection_amplitude * np.exp(1j * phases)
        desired_terms = cascaded_desired * theta
        interference_terms = cascaded_interference * theta

        h_desired = np.sum(desired_terms)
        h_interference = np.sum(interference_terms)

        signal_power_w = p_tx_w * np.abs(h_desired) ** 2
        denominator_w = p_int_w * np.abs(h_interference) ** 2 + noise_power_w + 1e-300

        d_signal_power = p_tx_w * (-2.0 * np.imag(desired_terms * np.conj(h_desired)))
        d_denominator = p_int_w * (-2.0 * np.imag(interference_terms * np.conj(h_interference)))
        return (d_signal_power * denominator_w - signal_power_w * d_denominator) / (denominator_w ** 2)

    def optimize_phases(
        self,
        cascaded_desired,
        cascaded_interference=None,
        p_tx_w=None,
        p_int_w=None,
        noise_power_w=None,
    ):
        p_tx_w, p_int_w, noise_power_w = self._objective_parameters(p_tx_w, p_int_w, noise_power_w)
        phase_alignment_continuous = np.mod(-np.angle(cascaded_desired), 2 * np.pi)
        phases = phase_alignment_continuous.copy()

        for _ in range(self.config.gradient_iterations):
            if cascaded_interference is None:
                gradient = self._signal_gradient(cascaded_desired, phases)
            else:
                gradient = self._sinr_gradient(
                    cascaded_desired,
                    cascaded_interference,
                    phases,
                    p_tx_w,
                    p_int_w,
                    noise_power_w,
                )

            max_abs_gradient = np.max(np.abs(gradient))
            if max_abs_gradient > self.config.gradient_epsilon:
                gradient = gradient / max_abs_gradient
            phases = np.mod(phases + self.config.gradient_step * gradient, 2 * np.pi)

        gradient_quantized = self.quantizer.quantize(phases)
        pa_quantized = self.quantizer.quantize(phase_alignment_continuous)

        gradient_score = sinr_objective_one(
            cascaded_desired,
            cascaded_interference,
            gradient_quantized,
            p_tx_w,
            p_int_w,
            noise_power_w,
            self.config.reflection_amplitude,
        )
        pa_score = sinr_objective_one(
            cascaded_desired,
            cascaded_interference,
            pa_quantized,
            p_tx_w,
            p_int_w,
            noise_power_w,
            self.config.reflection_amplitude,
        )
        return gradient_quantized if gradient_score >= pa_score else pa_quantized


class DiscretePSO2Bit(RISPhaseAlgorithm):


    def __init__(self, config, quantizer):
        super().__init__(config, quantizer, "Discrete PSO SINR-aware 2-bit")

    @staticmethod
    def _scores_from_indices(
        cascaded_desired,
        cascaded_interference,
        phase_indices,
        allowed_phases,
        p_tx_w,
        p_int_w,
        noise_power_w,
        reflection_amplitude,
    ):
        phases = allowed_phases[phase_indices]
        return sinr_objective_many(
            cascaded_desired,
            cascaded_interference,
            phases,
            p_tx_w,
            p_int_w,
            noise_power_w,
            reflection_amplitude,
        )

    def optimize_phases(
        self,
        cascaded_desired,
        cascaded_interference=None,
        p_tx_w=None,
        p_int_w=None,
        noise_power_w=None,
    ):
        p_tx_w, p_int_w, noise_power_w = self._objective_parameters(p_tx_w, p_int_w, noise_power_w)

        n = len(cascaded_desired)
        num_particles = self.config.pso_particles
        num_iterations = self.config.pso_iterations
        allowed_phases = self.config.allowed_phases
        reflection_amplitude = self.config.reflection_amplitude


        phase_alignment_continuous = np.mod(-np.angle(cascaded_desired), 2 * np.pi)
        pa_indices = self.quantizer.phases_to_indices(phase_alignment_continuous)


        positions = np.random.randint(0, 4, size=(num_particles, n))
        positions[0, :] = pa_indices


        num_near_pa = min(num_particles - 1, max(1, num_particles // 3))
        for particle_idx in range(1, 1 + num_near_pa):
            positions[particle_idx, :] = pa_indices
            mutation_probability = 0.05 + 0.10 * (particle_idx - 1) / max(1, num_near_pa - 1)
            mutation_mask = np.random.rand(n) < mutation_probability
            positions[particle_idx, mutation_mask] = np.random.randint(0, 4, size=np.sum(mutation_mask))

        personal_best_positions = positions.copy()
        personal_best_scores = self._scores_from_indices(
            cascaded_desired,
            cascaded_interference,
            personal_best_positions,
            allowed_phases,
            p_tx_w,
            p_int_w,
            noise_power_w,
            reflection_amplitude,
        )

        best_index = np.argmax(personal_best_scores)
        global_best_position = personal_best_positions[best_index].copy()
        global_best_score = personal_best_scores[best_index]


        weight_sum = self.config.pso_w + self.config.pso_c1 + self.config.pso_c2
        keep_probability = self.config.pso_w / weight_sum
        personal_probability = self.config.pso_c1 / weight_sum

        for iteration_idx in range(num_iterations):
            random_choice = np.random.rand(num_particles, n)
            new_positions = positions.copy()

            personal_mask = (random_choice >= keep_probability) & (
                random_choice < keep_probability + personal_probability
            )
            global_mask = random_choice >= keep_probability + personal_probability

            new_positions[personal_mask] = personal_best_positions[personal_mask]
            new_positions[global_mask] = np.broadcast_to(global_best_position, positions.shape)[global_mask]


            mutation_probability = 0.08 * (1.0 - iteration_idx / max(1, num_iterations - 1)) + 0.01
            mutation_mask = np.random.rand(num_particles, n) < mutation_probability
            random_states = np.random.randint(0, 4, size=(num_particles, n))
            new_positions[mutation_mask] = random_states[mutation_mask]


            new_positions[0, :] = pa_indices

            positions = new_positions

            scores = self._scores_from_indices(
                cascaded_desired,
                cascaded_interference,
                positions,
                allowed_phases,
                p_tx_w,
                p_int_w,
                noise_power_w,
                reflection_amplitude,
            )

            improved = scores > personal_best_scores
            personal_best_scores[improved] = scores[improved]
            personal_best_positions[improved] = positions[improved]

            best_index = np.argmax(personal_best_scores)
            if personal_best_scores[best_index] > global_best_score:
                global_best_score = personal_best_scores[best_index]
                global_best_position = personal_best_positions[best_index].copy()

        pso_phases = self.quantizer.indices_to_phases(global_best_position)
        pa_phases = self.quantizer.indices_to_phases(pa_indices)


        pso_score = sinr_objective_one(
            cascaded_desired,
            cascaded_interference,
            pso_phases,
            p_tx_w,
            p_int_w,
            noise_power_w,
            reflection_amplitude,
        )
        pa_score = sinr_objective_one(
            cascaded_desired,
            cascaded_interference,
            pa_phases,
            p_tx_w,
            p_int_w,
            noise_power_w,
            reflection_amplitude,
        )
        return pso_phases if pso_score >= pa_score else pa_phases


ContinuousPSO2Bit = DiscretePSO2Bit

class CoordinateDescent2Bit(RISPhaseAlgorithm):
    def __init__(self, config, quantizer):
        super().__init__(config, quantizer, "Coordinate descent SINR-aware 2-bit")

    def optimize_phases(
        self,
        cascaded_desired,
        cascaded_interference=None,
        p_tx_w=None,
        p_int_w=None,
        noise_power_w=None,
    ):
        p_tx_w, p_int_w, noise_power_w = self._objective_parameters(p_tx_w, p_int_w, noise_power_w)
        allowed_phases = self.config.allowed_phases
        reflection_amplitude = self.config.reflection_amplitude

        phases = self.quantizer.quantize(-np.angle(cascaded_desired))
        if cascaded_interference is None:
            cascaded_interference = np.zeros_like(cascaded_desired)

        theta = reflection_amplitude * np.exp(1j * phases)
        desired_terms = cascaded_desired * theta
        interference_terms = cascaded_interference * theta
        total_desired = np.sum(desired_terms)
        total_interference = np.sum(interference_terms)

        for _ in range(self.config.coordinate_descent_sweeps):
            for n in range(len(cascaded_desired)):
                old_desired_term = desired_terms[n]
                old_interference_term = interference_terms[n]

                best_phase = phases[n]
                best_desired_term = old_desired_term
                best_interference_term = old_interference_term
                best_score = -np.inf

                for candidate_phase in allowed_phases:
                    candidate_theta = reflection_amplitude * np.exp(1j * candidate_phase)
                    candidate_desired_term = cascaded_desired[n] * candidate_theta
                    candidate_interference_term = cascaded_interference[n] * candidate_theta

                    candidate_total_desired = total_desired - old_desired_term + candidate_desired_term
                    candidate_total_interference = total_interference - old_interference_term + candidate_interference_term

                    candidate_signal_power = p_tx_w * np.abs(candidate_total_desired) ** 2
                    candidate_denominator = p_int_w * np.abs(candidate_total_interference) ** 2 + noise_power_w + 1e-300
                    candidate_score = candidate_signal_power / candidate_denominator

                    if candidate_score > best_score:
                        best_score = candidate_score
                        best_phase = candidate_phase
                        best_desired_term = candidate_desired_term
                        best_interference_term = candidate_interference_term

                phases[n] = best_phase
                desired_terms[n] = best_desired_term
                interference_terms[n] = best_interference_term
                total_desired = total_desired - old_desired_term + best_desired_term
                total_interference = total_interference - old_interference_term + best_interference_term

        return phases


class MetricsCalculator:
    def __init__(self, config):
        self.config = config

    @staticmethod
    def q_function(x):
        return 0.5 * math.erfc(x / math.sqrt(2))

    def qam16_ber_awgn(self, sinr_linear):
        m = 16
        k = math.log2(m)
        coefficient = (4.0 / k) * (1.0 - 1.0 / math.sqrt(m))
        argument = math.sqrt((3.0 * k / (m - 1.0)) * sinr_linear)
        ber = coefficient * self.q_function(argument)
        return min(max(ber, 0.0), 0.5)

    def calculate(self, phases, cascaded_desired, cascaded_interference, p_tx_w, p_int_w):
        theta = self.config.reflection_amplitude * np.exp(1j * phases)
        h_desired = np.sum(cascaded_desired * theta)
        h_interference = np.sum(cascaded_interference * theta)

        signal_power_w = p_tx_w * np.abs(h_desired) ** 2
        interference_power_w = p_int_w * np.abs(h_interference) ** 2
        noise_power_w = self.config.noise_power_w

        snr_linear = signal_power_w / noise_power_w
        sinr_linear = signal_power_w / (interference_power_w + noise_power_w)

        snr_db = 10 * np.log10(snr_linear + 1e-300)
        sinr_db = 10 * np.log10(sinr_linear + 1e-300)
        spectral_efficiency = np.log2(1.0 + sinr_linear)
        throughput_mbps = spectral_efficiency * self.config.bandwidth_hz / 1e6
        ber = self.qam16_ber_awgn(sinr_linear)

        return {
            "SNR_dB": snr_db,
            "SINR_dB": sinr_db,
            "Spectral_Efficiency": spectral_efficiency,
            "Throughput_Mbps": throughput_mbps,
            "BER": ber,
            "Signal_Power_W": signal_power_w,
            "Interference_Power_W": interference_power_w,
            "Noise_Power_W": noise_power_w,
        }


class RISSimulation:
    def __init__(self, config):
        self.config = config
        self.quantizer = PhaseQuantizer2Bit(config)
        self.channel_model = ChannelModel(config)
        self.metrics_calculator = MetricsCalculator(config)
        self.algorithms = [
            FixedPhases2Bit(config, self.quantizer),
            RandomPhases2Bit(config, self.quantizer),
            PhaseAlignment2Bit(config, self.quantizer),
            GradientAscent2Bit(config, self.quantizer),
            DiscretePSO2Bit(config, self.quantizer),
            CoordinateDescent2Bit(config, self.quantizer),
        ]

    @staticmethod
    def _make_cascaded_channels(g_bs_ris, h_ris_user, g_int_ris):
        return h_ris_user * g_bs_ris, h_ris_user * g_int_ris

    def _measure_algorithm(self, algorithm, cascaded_desired, cascaded_interference, p_tx_w, p_int_w):
        start_time = time.perf_counter()
        phases = algorithm.optimize_phases(
            cascaded_desired=cascaded_desired,
            cascaded_interference=cascaded_interference,
            p_tx_w=p_tx_w,
            p_int_w=p_int_w,
            noise_power_w=self.config.noise_power_w,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return phases, elapsed_ms

    def _empty_results(self, x_key, x_values, metric_keys):
        results = {}
        for algorithm in self.algorithms:
            results[algorithm.name] = {x_key: x_values.copy()}
            for metric_key in metric_keys:
                results[algorithm.name][metric_key] = np.zeros(len(x_values))
        return results

    def _average_results(self, results, metric_keys):
        for algorithm in self.algorithms:
            for metric_key in metric_keys:
                results[algorithm.name][metric_key] /= self.config.monte_carlo_runs
        return results

    def _add_gain_over_phase_alignment(self, results, metric_key="SINR_dB"):
        baseline_name = "Phase alignment 2-bit"
        baseline = results[baseline_name][metric_key]
        gain_key = f"{metric_key}_Gain_over_PhaseAlignment"
        for method_name in results:
            results[method_name][gain_key] = results[method_name][metric_key] - baseline
        return results

    def run_power_sweep(self, profile):
        ris_array = RISArray(self.config, nx_elements=8, ny_elements=8)
        p_tx_dbm_values = profile.power_sweep_dbm_values
        p_int_w = self.config.dbm_to_w(profile.fixed_p_int_dbm)
        optimization_p_tx_w = self.config.dbm_to_w(profile.fixed_p_tx_dbm)

        metric_keys = [
            "SINR_dB",
            "Spectral_Efficiency",
            "BER",
            "Throughput_Mbps",
        ]
        results = self._empty_results("P_tx_dBm", p_tx_dbm_values, metric_keys)

        for mc in range(self.config.monte_carlo_runs):
            print(f"{profile.name}: мощность передатчика, Монте-Карло {mc + 1}/{self.config.monte_carlo_runs}")
            g_bs_ris, h_ris_user, g_int_ris = self.channel_model.generate_channels(
                ris_array, profile.interference_position
            )
            cascaded_desired, cascaded_interference = self._make_cascaded_channels(g_bs_ris, h_ris_user, g_int_ris)

            algorithm_phases = {}
            for algorithm in self.algorithms:
                phases, _ = self._measure_algorithm(
                    algorithm,
                    cascaded_desired,
                    cascaded_interference,
                    optimization_p_tx_w,
                    p_int_w,
                )
                algorithm_phases[algorithm.name] = phases

            for p_idx, p_tx_dbm in enumerate(p_tx_dbm_values):
                p_tx_w = self.config.dbm_to_w(p_tx_dbm)
                for algorithm in self.algorithms:
                    metrics = self.metrics_calculator.calculate(
                        algorithm_phases[algorithm.name],
                        cascaded_desired,
                        cascaded_interference,
                        p_tx_w,
                        p_int_w,
                    )
                    for metric_key in metric_keys:
                        results[algorithm.name][metric_key][p_idx] += metrics[metric_key]

        results = self._average_results(results, metric_keys)
        return self._add_gain_over_phase_alignment(results, "SINR_dB")

    def run_ris_size_sweep(self, profile):
        ris_sizes = [(4, 4), (8, 8), (12, 12), (16, 16)]
        n_values = np.array([nx * ny for nx, ny in ris_sizes])
        p_tx_w = self.config.dbm_to_w(profile.fixed_p_tx_dbm)
        p_int_w = self.config.dbm_to_w(profile.fixed_p_int_dbm)

        metric_keys = ["SNR_dB", "SINR_dB", "BER", "Complexity_ms"]
        results = self._empty_results("N", n_values, metric_keys)

        for n_idx, (nx, ny) in enumerate(ris_sizes):
            print(f"{profile.name}: число элементов RIS, размер {nx}x{ny}")
            ris_array = RISArray(self.config, nx_elements=nx, ny_elements=ny)
            for mc in range(self.config.monte_carlo_runs):
                print(f"  Монте-Карло {mc + 1}/{self.config.monte_carlo_runs}")
                g_bs_ris, h_ris_user, g_int_ris = self.channel_model.generate_channels(
                    ris_array, profile.interference_position
                )
                cascaded_desired, cascaded_interference = self._make_cascaded_channels(g_bs_ris, h_ris_user, g_int_ris)

                for algorithm in self.algorithms:
                    phases, complexity_ms = self._measure_algorithm(
                        algorithm,
                        cascaded_desired,
                        cascaded_interference,
                        p_tx_w,
                        p_int_w,
                    )
                    metrics = self.metrics_calculator.calculate(
                        phases,
                        cascaded_desired,
                        cascaded_interference,
                        p_tx_w,
                        p_int_w,
                    )
                    for metric_key in ["SNR_dB", "SINR_dB", "BER"]:
                        results[algorithm.name][metric_key][n_idx] += metrics[metric_key]
                    results[algorithm.name]["Complexity_ms"][n_idx] += complexity_ms

        results = self._average_results(results, metric_keys)
        return self._add_gain_over_phase_alignment(results, "SINR_dB")

    def run_interference_sweep(self, profile):
        ris_array = RISArray(self.config, nx_elements=8, ny_elements=8)
        p_tx_w = self.config.dbm_to_w(profile.fixed_p_tx_dbm)
        p_int_dbm_values = profile.interference_sweep_dbm_values

        metric_keys = [
            "SINR_dB",
            "Spectral_Efficiency",
            "BER",
            "Throughput_Mbps",
            "Complexity_ms",
        ]
        results = self._empty_results("P_int_dBm", p_int_dbm_values, metric_keys)

        for mc in range(self.config.monte_carlo_runs):
            print(f"{profile.name}: мощность помехи, Монте-Карло {mc + 1}/{self.config.monte_carlo_runs}")
            g_bs_ris, h_ris_user, g_int_ris = self.channel_model.generate_channels(
                ris_array, profile.interference_position
            )
            cascaded_desired, cascaded_interference = self._make_cascaded_channels(g_bs_ris, h_ris_user, g_int_ris)

            for p_idx, p_int_dbm in enumerate(p_int_dbm_values):
                p_int_w = self.config.dbm_to_w(p_int_dbm)
                for algorithm in self.algorithms:
                    phases, complexity_ms = self._measure_algorithm(
                        algorithm,
                        cascaded_desired,
                        cascaded_interference,
                        p_tx_w,
                        p_int_w,
                    )
                    metrics = self.metrics_calculator.calculate(
                        phases,
                        cascaded_desired,
                        cascaded_interference,
                        p_tx_w,
                        p_int_w,
                    )
                    for metric_key in [
                        "SINR_dB",
                        "Spectral_Efficiency",
                        "BER",
                        "Throughput_Mbps",
                    ]:
                        results[algorithm.name][metric_key][p_idx] += metrics[metric_key]
                    results[algorithm.name]["Complexity_ms"][p_idx] += complexity_ms

        results = self._average_results(results, metric_keys)
        return self._add_gain_over_phase_alignment(results, "SINR_dB")

    def run_profile(self, profile):
        return {
            "power": self.run_power_sweep(profile),
            "size": self.run_ris_size_sweep(profile),
            "interference": self.run_interference_sweep(profile),
        }


class Plotter:
    def __init__(self, config):
        self.config = config


        self.method_labels_ru = {
            "Fixed phases 2-bit": "Фиксированные",
            "Random phases 2-bit": "Случайные",
            "Phase alignment 2-bit": "Согласование фаз",
            "Gradient ascent SINR-aware 2-bit": "Градиент (SINR)",
            "Discrete PSO SINR-aware 2-bit": "Дискретный PSO (SINR)",
            "Continuous PSO SINR-aware 2-bit": "PSO (SINR)",
            "Coordinate descent SINR-aware 2-bit": "Коорд. спуск (SINR)",
        }


        self.baseline_method_styles = {
            "Fixed phases 2-bit": {
                "label": "Фиксированные",
                "color": "tab:brown",
                "marker": ".",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 9,
                "alpha": 0.95,
                "zorder": 8,
                "markerfacecolor": "tab:brown",
            },
            "Random phases 2-bit": {
                "label": "Случайные",
                "color": "tab:orange",
                "marker": "s",
                "linestyle": "--",
                "linewidth": 1.9,
                "markersize": 7.6,
                "alpha": 0.95,
                "zorder": 4,
                "markerfacecolor": "white",
            },
            "Phase alignment 2-bit": {
                "label": "Согласование фаз",
                "color": "mediumseagreen",
                "marker": "^",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 6.6,
                "alpha": 0.84,
                "zorder": 9,
                "markerfacecolor": "white",
            },
            "Gradient ascent SINR-aware 2-bit": {
                "label": "Градиент (SINR)",
                "color": "tab:red",
                "marker": "_",
                "linestyle": "--",
                "linewidth": 2.0,
                "markersize": 14,
                "alpha": 0.92,
                "zorder": 7,
                "markerfacecolor": "tab:red",
            },
            "Discrete PSO SINR-aware 2-bit": {
                "label": "Дискретный PSO (SINR)",
                "color": "tab:purple",
                "marker": "|",
                "linestyle": ":",
                "linewidth": 2.3,
                "markersize": 14,
                "alpha": 0.96,
                "zorder": 10,
                "markerfacecolor": "thistle",
            },
            "Coordinate descent SINR-aware 2-bit": {
                "label": "Коорд. спуск (SINR)",
                "color": "tab:blue",
                "marker": "o",
                "linestyle": "-.",
                "linewidth": 2.1,
                "markersize": 8.8,
                "alpha": 0.95,
                "zorder": 5,
                "markerfacecolor": "white",
            },
        }


        self.stress_method_styles = {
            "Fixed phases 2-bit": {
                "label": "Фиксированные",
                "color": "tab:blue",
                "marker": "o",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 7.5,
                "alpha": 1.0,
                "zorder": 2,
                "markerfacecolor": "tab:blue",
            },
            "Random phases 2-bit": {
                "label": "Случайные",
                "color": "tab:orange",
                "marker": "s",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 6.0,
                "alpha": 1.0,
                "zorder": 2,
                "markerfacecolor": "tab:orange",
            },
            "Phase alignment 2-bit": {
                "label": "Согласование фаз",
                "color": "tab:green",
                "marker": "^",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 5.0,
                "alpha": 1.0,
                "zorder": 5,
                "markerfacecolor": "tab:green",
            },
            "Gradient ascent SINR-aware 2-bit": {
                "label": "Градиент (SINR)",
                "color": "tab:red",
                "marker": "x",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 7.0,
                "alpha": 1.0,
                "zorder": 4,
                "markerfacecolor": "tab:red",
            },
            "Discrete PSO SINR-aware 2-bit": {
                "label": "Дискретный PSO (SINR)",
                "color": "tab:purple",
                "marker": "d",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 9.0,
                "alpha": 0.70,
                "zorder": 3,
                "markerfacecolor": "tab:purple",
            },
            "Coordinate descent SINR-aware 2-bit": {
                "label": "Коорд. спуск (SINR)",
                "color": "tab:brown",
                "marker": "*",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 8.0,
                "alpha": 0.90,
                "zorder": 6,
                "markerfacecolor": "tab:brown",
            },
        }


        self.baseline_marker_offset_factors = {


            "Fixed phases 2-bit": 0.00,
            "Random phases 2-bit": -0.06,
            "Phase alignment 2-bit": -0.02,
            "Gradient ascent SINR-aware 2-bit": 0.02,
            "Discrete PSO SINR-aware 2-bit": 0.06,
            "Continuous PSO SINR-aware 2-bit": 0.06,
            "Coordinate descent SINR-aware 2-bit": 0.10,
        }

        if self.config.save_figures:
            Path(self.config.figures_dir).mkdir(parents=True, exist_ok=True)

    def _style(self, method_name, style_mode="baseline"):
        if style_mode == "stress":
            styles = self.stress_method_styles
        else:
            styles = self.baseline_method_styles

        return styles.get(
            method_name,
            {
                "label": method_name,
                "color": None,
                "marker": "o",
                "linestyle": "-",
                "linewidth": 2.0,
                "markersize": 6,
                "alpha": 1.0,
                "zorder": 2,
                "markerfacecolor": "white",
            },
        )

    def _ru_name(self, method_name):
        return self.method_labels_ru.get(method_name, method_name)

    def _finish(self, filename=None):
        if self.config.save_figures and filename:
            path = Path(self.config.figures_dir) / filename
            plt.savefig(path, dpi=200, bbox_inches="tight")
            print(f"Сохранено: {path}")
        plt.show()

    @staticmethod
    def _marker_offset(x_values, factor):
        x = np.asarray(x_values, dtype=float)
        if len(x) < 2:
            return 0.0
        diffs = np.diff(np.sort(np.unique(x)))
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            return 0.0
        return factor * np.min(diffs)

    def _plot_lines_on_axis(self, ax, results, x_key, y_key, xlabel, ylabel, title, semilogy=False, style_mode="baseline"):
        legend_handles = []
        legend_labels = []

        for method_name, data in results.items():
            style = self._style(method_name, style_mode)
            x_values = np.asarray(data[x_key])
            y_values = np.asarray(data[y_key])

            line_fn = ax.semilogy if semilogy else ax.plot
            (line_handle,) = line_fn(
                x_values,
                y_values,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                alpha=style["alpha"],
                zorder=style["zorder"],
                label=style["label"],
            )

            if style_mode == "baseline":
                marker_factor = self.baseline_marker_offset_factors.get(method_name, 0.0)
            else:
                marker_factor = 0.0

            marker_dx = self._marker_offset(x_values, marker_factor)

            if style["marker"] == "x":
                ax.plot(
                    x_values + marker_dx,
                    y_values,
                    linestyle="None",
                    marker=style["marker"],
                    markersize=style["markersize"],
                    markeredgewidth=1.4,
                    color=style["color"],
                    alpha=style["alpha"],
                    zorder=style["zorder"] + 2,
                )
            else:
                ax.plot(
                    x_values + marker_dx,
                    y_values,
                    linestyle="None",
                    marker=style["marker"],
                    markersize=style["markersize"],
                    markeredgewidth=1.3,
                    markeredgecolor=style["color"],
                    markerfacecolor=style["markerfacecolor"],
                    color=style["color"],
                    alpha=style["alpha"],
                    zorder=style["zorder"] + 2,
                )


            if style["marker"] == "x":
                legend_handle = plt.Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=style["linewidth"],
                    marker=style["marker"],
                    markersize=style["markersize"],
                    markeredgewidth=1.4,
                    alpha=style["alpha"],
                )
            else:
                legend_handle = plt.Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=style["linewidth"],
                    marker=style["marker"],
                    markersize=style["markersize"],
                    markeredgewidth=1.3,
                    markeredgecolor=style["color"],
                    markerfacecolor=style["markerfacecolor"],
                    alpha=style["alpha"],
                )

            legend_handles.append(legend_handle)
            legend_labels.append(style["label"])

        ax.grid(True, which="both", alpha=0.65)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        return legend_handles, legend_labels

    def _plot_grid(self, results, x_key, xlabel, plots, figure_title, filename, style_mode="baseline"):
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.ravel()
        fig.suptitle(figure_title, fontsize=14, y=0.98)

        handles = None
        labels = None
        for ax, (y_key, ylabel, title, semilogy) in zip(axes, plots):
            h, l = self._plot_lines_on_axis(
                ax, results, x_key, y_key, xlabel, ylabel, title, semilogy, style_mode
            )
            if handles is None:
                handles, labels = h, l

        for ax in axes[len(plots):]:
            ax.axis("off")

        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=3,
            fontsize=10,
            frameon=True,
        )
        fig.tight_layout(rect=(0.02, 0.09, 0.98, 0.95))
        self._finish(filename)

    @staticmethod
    def _style_mode_for_profile(profile):
        return "stress" if profile.file_prefix == "stress" else "baseline"

    def plot_power_sweep(self, results, profile):
        plots = [
            ("SINR_dB", "SINR, дБ", "SINR от мощности передатчика", False),
            ("Spectral_Efficiency", "Спектральная эффективность, бит/с/Гц", "Спектральная эффективность от мощности передатчика", False),
            ("BER", "BER", "BER от мощности передатчика", True),
            ("Throughput_Mbps", "Пропускная способность, Мбит/с", "Пропускная способность от мощности передатчика", False),
            ("SINR_dB_Gain_over_PhaseAlignment", "ΔSINR к согласованию фаз, дБ", "Выигрыш по SINR относительно согласования фаз", False),
        ]
        self._plot_grid(
            results,
            "P_tx_dBm",
            "Мощность передатчика P_tx, дБм",
            plots,
            f"{profile.name}: зависимость от мощности передатчика",
            f"{profile.file_prefix}_power_sweep.png",
            self._style_mode_for_profile(profile),
        )

    def plot_ris_size_sweep(self, results, profile):
        plots = [
            ("SNR_dB", "SNR, дБ", "SNR от числа элементов RIS", False),
            ("SINR_dB", "SINR, дБ", "SINR от числа элементов RIS", False),
            ("Complexity_ms", "Время расчёта, мс", "Время расчёта от числа элементов RIS", False),
            ("BER", "BER", "BER от числа элементов RIS", True),
            ("SINR_dB_Gain_over_PhaseAlignment", "ΔSINR к согласованию фаз, дБ", "Выигрыш по SINR относительно согласования фаз", False),
        ]
        self._plot_grid(
            results,
            "N",
            "Число элементов RIS, N",
            plots,
            f"{profile.name}: зависимость от числа элементов RIS",
            f"{profile.file_prefix}_ris_size_sweep.png",
            self._style_mode_for_profile(profile),
        )

    def plot_interference_sweep(self, results, profile):
        plots = [
            ("SINR_dB", "SINR, дБ", "SINR от мощности помехи", False),
            ("Spectral_Efficiency", "Спектральная эффективность, бит/с/Гц", "Спектральная эффективность от мощности помехи", False),
            ("BER", "BER", "BER от мощности помехи", True),
            ("Throughput_Mbps", "Пропускная способность, Мбит/с", "Пропускная способность от мощности помехи", False),
            ("SINR_dB_Gain_over_PhaseAlignment", "ΔSINR к согласованию фаз, дБ", "Выигрыш по SINR относительно согласования фаз", False),
        ]
        self._plot_grid(
            results,
            "P_int_dBm",
            "Мощность помехи P_int, дБм",
            plots,
            f"{profile.name}: зависимость от мощности помехи",
            f"{profile.file_prefix}_interference_sweep.png",
            self._style_mode_for_profile(profile),
        )

    def plot_3d_size_stress(self, scenario_b_results):
        fig = plt.figure(figsize=(13, 9))
        ax = fig.add_subplot(111, projection="3d")

        for method_name, data in scenario_b_results.items():
            style = self._style(method_name, "stress")
            ax.plot(
                data["N"],
                data["Complexity_ms"],
                data["SINR_dB"],
                marker=style["marker"],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=2.5,
                markersize=style["markersize"],
                alpha=style["alpha"],
                label=style["label"],
            )

        ax.set_xlabel("Число элементов RIS, N", labelpad=12)
        ax.set_ylabel("Время расчёта, мс", labelpad=12)
        ax.set_zlabel("SINR, дБ", labelpad=12)
        ax.set_title("Жёсткий режим: число элементов RIS, время расчёта и SINR", pad=20)
        ax.grid(True)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
        ax.view_init(elev=25, azim=-55)
        fig.tight_layout()
        self._finish("stress_3d_N_time_SINR.png")

    def plot_3d_interference_stress(self, scenario_e_results):
        fig = plt.figure(figsize=(13, 9))
        ax = fig.add_subplot(111, projection="3d")

        for method_name, data in scenario_e_results.items():
            style = self._style(method_name, "stress")
            ax.plot(
                data["P_int_dBm"],
                data["SINR_dB"],
                data["Spectral_Efficiency"],
                marker=style["marker"],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=2.5,
                markersize=style["markersize"],
                alpha=style["alpha"],
                label=style["label"],
            )

        ax.set_xlabel("Мощность помехи P_int, дБм", labelpad=12)
        ax.set_ylabel("SINR, дБ", labelpad=12)
        ax.set_zlabel("Спектральная эффективность, бит/с/Гц", labelpad=12)
        ax.set_title("Жёсткий режим: мощность помехи, SINR и спектральная эффективность", pad=20)
        ax.grid(True)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
        ax.view_init(elev=25, azim=-55)
        fig.tight_layout()
        self._finish("stress_3d_interference_SINR_SE.png")

    def print_quality_complexity_table(self, scenario_b_results, profile):
        n_max = int(next(iter(scenario_b_results.values()))["N"][-1])
        header = (
            f"{'Метод':28s} | "
            f"{'SINR, дБ':>9s} | "
            f"{'Время, мс':>10s} | "
            f"{'ΔSINR, дБ':>10s} | "
            f"{'BER':>11s}"
        )

        print()
        print("=" * len(header))
        print(f"{profile.name}: качество и вычислительная сложность при N = {n_max}")
        print("Чем выше SINR и ниже время расчёта, тем практичнее метод.")
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        for method_name, data in scenario_b_results.items():
            method_label = self._ru_name(method_name)
            print(
                f"{method_label:28s} | "
                f"{data['SINR_dB'][-1]:9.2f} | "
                f"{data['Complexity_ms'][-1]:10.3f} | "
                f"{data['SINR_dB_Gain_over_PhaseAlignment'][-1]:10.2f} | "
                f"{data['BER'][-1]:11.3e}"
            )
        print("=" * len(header))


def main():
    config = SystemConfig()
    np.random.seed(config.random_seed)

    print("============================================================")
    print("Пассивная 2-битная RIS: базовый и жёсткий режимы")
    print("============================================================")
    print(f"Рабочая частота = {config.carrier_frequency_hz / 1e9:.2f} ГГц")
    print(f"Полоса частот = {config.bandwidth_hz / 1e6:.2f} МГц")
    print(f"Длина волны = {config.wavelength:.6e} м")
    print(f"Шаг элементов RIS = {config.element_spacing:.6e} м")
    print(f"Пассивная потеря отражения RIS = {config.passive_reflection_loss_db:.2f} дБ")
    print(f"Амплитуда отражения RIS = {config.reflection_amplitude:.3f}")
    print(f"Шумовая фигура приёмника = {config.noise_figure_db:.2f} дБ")
    print(f"Мощность шума = {config.noise_power_dbm:.2f} дБм")
    print(f"Базовая позиция помехи = {config.interference_position_baseline}")
    print(f"Жёсткая позиция помехи = {config.interference_position_stress}")
    print(f"Число прогонов Монте-Карло = {config.monte_carlo_runs}")
    print(f"Дискретный PSO: частиц = {config.pso_particles}, итераций = {config.pso_iterations}")
    print(f"Координатный спуск: проходов = {config.coordinate_descent_sweeps}")
    print("============================================================")

    simulation = RISSimulation(config)
    plotter = Plotter(config)
    profiles = config.make_profiles()

    all_results = {}
    for profile in profiles:
        print()
        print("============================================================")
        print(f"Расчёт: {profile.name}")
        print(f"Позиция помехи = {profile.interference_position}")
        print(f"Фиксированная P_tx = {profile.fixed_p_tx_dbm:.2f} дБм")
        print(f"Фиксированная P_int = {profile.fixed_p_int_dbm:.2f} дБм")
        print("============================================================")
        all_results[profile.file_prefix] = simulation.run_profile(profile)


    for profile in profiles:
        results = all_results[profile.file_prefix]
        print(f"\nПостроение графиков: {profile.name}, мощность передатчика...")
        plotter.plot_power_sweep(results["power"], profile)
        print(f"\nПостроение графиков: {profile.name}, число элементов RIS...")
        plotter.plot_ris_size_sweep(results["size"], profile)
        print(f"\nПостроение графиков: {profile.name}, мощность помехи...")
        plotter.plot_interference_sweep(results["interference"], profile)


    stress_profile = profiles[1]
    stress_results = all_results[stress_profile.file_prefix]

    print("\nПостроение итогового 3D-графика: число элементов RIS, время расчёта и SINR...")
    plotter.plot_3d_size_stress(stress_results["size"])

    print("\nПостроение итогового 3D-графика: мощность помехи, SINR и спектральная эффективность...")
    plotter.plot_3d_interference_stress(stress_results["interference"])


    print("\nИтоговые таблицы качества и сложности...")
    for profile in profiles:
        plotter.print_quality_complexity_table(all_results[profile.file_prefix]["size"], profile)

    print("\nГотово.")


if __name__ == "__main__":
    main()
