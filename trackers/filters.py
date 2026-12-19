"""Adaptive signal smoothing filters for noisy pose-estimation landmarks."""

import math


class OneEuroFilter:
    """
    One-Euro adaptive low-pass filter (Casiez et al., CHI 2012).

    At low angular velocities, cutoff stays near `min_cutoff` to suppress webcam
    landmark jitter. At high velocities, cutoff increases proportionally to `beta`
    so fast repetitions experience minimal phase lag.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _smoothing_factor(dt: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    @staticmethod
    def _exponential_smoothing(alpha: float, x: float, x_prev: float) -> float:
        return alpha * x + (1.0 - alpha) * x_prev

    def reset(self) -> None:
        """Reset filter state for a new exercise set."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, timestamp_s: float) -> float:
        """Filter a scalar signal value at `timestamp_s` (seconds)."""
        if self._t_prev is None or self._x_prev is None:
            self._t_prev = timestamp_s
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        dt = max(timestamp_s - self._t_prev, 1e-4)
        dx = (x - self._x_prev) / dt

        a_d = self._smoothing_factor(dt, self.d_cutoff)
        dx_hat = self._exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._smoothing_factor(dt, cutoff)
        x_hat = self._exponential_smoothing(a, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp_s
        return x_hat
