"""Likelihood adapters: run 007, NetBouncer, SCORE, and set-reduce inside the FIVES loop.

FIVES asks its inference system for one thing: per round, a likelihood for every suspect, i.e., how well a
fault at that suspect explains the round's observations. FIVES multiplies the likelihoods across rounds.
Each adapter below turns the quantity its algorithm computes into such a likelihood.

Flow paths are unknown under ECMP / adaptive routing, so each adapter spreads a flow over its candidate paths:
a suspect's exposure h is the share of a record's traffic expected to cross it (the traced path decides for
active probes when `path_aware=True`).

NetBouncer yields a true (Binomial) likelihood. 007, SCORE, and set-reduce yield scores in [ERROR_RATE, 1],
which are heuristics: they rank suspects but are not probabilities of the observed data.
"""

import math
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

from .inference import InferenceEngine, SetIntersectionInference, _binom_logpmf
from .perturbations import ComponentReset
from .systems import NetworkSystem, TelemetryRecord, TelemetryWindow


# Probability that a heuristic engine's verdict for one round is wrong. Keeps one noisy round from ruling out
# a suspect for good.
ERROR_RATE = 0.05
SYMPTOM_ALPHA = 1.0e-3


class LikelihoodAdapter(InferenceEngine):
    """Multiplies per-round suspect likelihoods across rounds, starting from a uniform prior."""

    def __init__(self, system: NetworkSystem, path_aware: bool, bg_noise_prob: float):
        self.system = system
        self.path_aware = path_aware
        self.bg_noise_prob = bg_noise_prob
        self.candidates: List[int] = []
        self.log_post = np.zeros(0)
        self.node_drop_prob: Dict[int, float] = {}
        self.estimated_drop_prob = 0.0
        self._history: List[TelemetryWindow] = []

    def round_log_likelihoods(self, window: TelemetryWindow) -> np.ndarray:
        """Log-likelihood of `window` for each candidate, given everything observed so far."""
        raise NotImplementedError

    def reset(self, candidate_nodes: Sequence[int]) -> None:
        self.candidates = list(candidate_nodes)
        self.log_post = np.full(len(self.candidates), -math.log(len(self.candidates)))
        self.node_drop_prob = {}
        self._history = []

    def update(self, window: TelemetryWindow) -> None:
        self._history.append(window)
        self.node_drop_prob = {c: self._fit_drop_rate(c) for c in self.candidates}
        total = np.zeros(len(self.candidates))
        for past in self._history:
            total += self.round_log_likelihoods(past)
        self.log_post = total - float(logsumexp(total))
        probs = np.exp(self.log_post)
        self.estimated_drop_prob = float(sum(p * self.node_drop_prob[c] for p, c in zip(probs, self.candidates)))

    def posteriors(self) -> Dict[int, float]:
        return {c: float(p) for c, p in zip(self.candidates, np.exp(self.log_post))}

    def equivalence_set(self, cred_mass: float = 0.95) -> Set[int]:
        """Smallest set holding `cred_mass`, extended to suspects tied with its last member."""
        probs = np.exp(self.log_post)
        chosen: Set[int] = set()
        mass = 0.0
        last = math.inf
        for i in np.argsort(-probs, kind="stable"):
            if mass >= cred_mass and last - self.log_post[i] > 0.05:
                break
            chosen.add(self.candidates[int(i)])
            mass += float(probs[i])
            last = float(self.log_post[i])
        return chosen

    def exposure(self, rec: TelemetryRecord, node: int, window: TelemetryWindow) -> float:
        """Share of `rec`'s traffic that a fault at `node` could have affected."""
        if isinstance(window.perturbation, ComponentReset) and window.perturbation.node == node:
            return 0.0
        if rec.is_probe and self.path_aware:
            assert len(rec.traced_path) > 0
            return 1.0 if node in rec.traced_path else 0.0
        return sum(w for path, w in rec.path_weights if node in path)

    def _fit_drop_rate(self, node: int) -> float:
        """NetBouncer's estimator for one faulty device: weighted least-squares fit of loss rate against exposure."""
        num = den = 0.0
        for window in self._history:
            for rec in window.records:
                h = self.exposure(rec, node, window)
                if rec.is_probe and 0.0 < h < 1.0:
                    # The stream took one unknown path, so its loss rate does not scale with h.
                    continue
                # Weight by traffic volume: a small probe stream measures a loss rate far less precisely.
                num += h * (rec.packets_bad - self.bg_noise_prob * rec.packets_sent)
                den += h * h * rec.packets_sent
        if den == 0.0:
            return self.bg_noise_prob
        return min(0.9999, max(self.bg_noise_prob, num / den))

    def _baseline(self) -> Dict[Tuple[int, int], TelemetryRecord]:
        first = self._history[0]
        assert first.perturbation is None
        return {rec.pair: rec for rec in first.records}

    def _has_symptom(self, rec: TelemetryRecord) -> bool:
        return float(binom.sf(rec.packets_bad - 1, rec.packets_sent, self.bg_noise_prob)) < SYMPTOM_ALPHA


class NetBouncerAdapter(LikelihoodAdapter):
    """Fits a drop rate per suspect as NetBouncer does, then scores the observed drops under that rate."""

    def round_log_likelihoods(self, window: TelemetryWindow) -> np.ndarray:
        out = np.zeros(len(self.candidates))
        for i, c in enumerate(self.candidates):
            for rec in window.records:
                h = self.exposure(rec, c, window)
                rate = h * self.node_drop_prob[c] + (1.0 - h) * self.bg_noise_prob
                if rec.is_probe and 0.0 < h < 1.0:
                    # All probes in a stream hash onto one path: they all cross the suspect or none do.
                    hit = _binom_logpmf(rec.packets_bad, rec.packets_sent, self.node_drop_prob[c])
                    miss = _binom_logpmf(rec.packets_bad, rec.packets_sent, self.bg_noise_prob)
                    out[i] += float(logsumexp([math.log(h) + hit, math.log(1.0 - h) + miss]))
                else:
                    out[i] += _binom_logpmf(rec.packets_bad, rec.packets_sent, rate)
        return out


class DoubleO7Adapter(LikelihoodAdapter):
    """Compares the votes each suspect should receive with the votes it does receive.

    In 007, every bad flow votes for the devices on its path. If a suspect is at fault, its votes scale with
    its exposure, so a perturbation that halves its exposure should halve the votes. The score is one minus
    the gap between the expected and the observed fraction of votes.
    """

    def round_log_likelihoods(self, window: TelemetryWindow) -> np.ndarray:
        base = self._baseline()
        out = np.zeros(len(self.candidates))
        if window.perturbation is None:
            return out
        for i, c in enumerate(self.candidates):
            for rec in window.records:
                h = self.exposure(rec, c, window)
                votes = max(0.0, rec.packets_bad / rec.packets_sent - self.bg_noise_prob)
                if rec.is_probe or rec.is_mirror:
                    expected, full = h, self.node_drop_prob[c]
                else:
                    before = base[rec.pair]
                    h0 = sum(w for path, w in before.path_weights if c in path)
                    if h0 == 0.0:
                        continue
                    expected = h / h0
                    full = max(0.0, before.packets_bad / before.packets_sent - self.bg_noise_prob)
                if full <= 0.0:
                    continue
                gap = min(1.0, abs(votes / full - expected))
                out[i] += math.log(1.0 - (1.0 - ERROR_RATE) * gap)
        return out


class ScoreAdapter(LikelihoodAdapter):
    """Scores a suspect by SCORE's two criteria: does it cover the bad flows, and are its flows bad?"""

    def round_log_likelihoods(self, window: TelemetryWindow) -> np.ndarray:
        out = np.zeros(len(self.candidates))
        for i, c in enumerate(self.candidates):
            for rec in window.records:
                covered = self.exposure(rec, c, window) > 0.0
                agrees = covered == self._has_symptom(rec)
                out[i] += math.log(1.0 - ERROR_RATE if agrees else ERROR_RATE)
        return out


class SetReduceAdapter(LikelihoodAdapter):
    """Gives 1 to suspects consistent with a round's pass/fail verdict and ERROR_RATE to the others."""

    def round_log_likelihoods(self, window: TelemetryWindow) -> np.ndarray:
        engine = SetIntersectionInference(self.system, path_aware=self.path_aware, bg_noise_prob=self.bg_noise_prob)
        engine.reset(self.candidates)
        engine.update(self._history[0])
        engine.suspects = set(self.candidates)
        engine.update(window)
        return np.array([0.0 if c in engine.suspects else math.log(ERROR_RATE) for c in self.candidates])
