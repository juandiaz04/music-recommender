"""The %HRR fuzzy controller and energy calculator, as a module.

Canonical copy. `2.Energy Calculator (HRR).ipynb` develops and calibrates it, and
`9. Final system.ipynb` carries an inline copy because it is an adapted version of the
original notebook, which defined these classes a second time. New code should import
from here rather than add a third copy.

**The rule base is unchanged from the original system.** What changed is how its two
inputs are defined and scaled:

* absolute %HRmax from `208 - 0.7*age` becomes %HRR from the session's measured
  HR_rest and HR_max, with the ACSM cut points rebuilt for the reserve (30/40/60/90 %
  rather than 57/64/77/96 %);
* a 1-minute difference becomes the least-squares slope over a 3-minute window. The
  variance of the difference is `2*sigma^2` against `0.1*sigma^2` for the slope, and
  with tau ~= 135 s three minutes is about 1.3 time constants of the plant.

The output is clipped to [0, 1]: outside that range it is not a valid Spotify `energy`.
"""
from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

__all__ = ["A_SLOPE", "B_SLOPE", "VAR_LIMIT", "WINDOW_MIN", "W", "HRR_ZONES",
           "SLOPE_KERNEL", "slope_series", "FuzzyController", "EnergyCalculator"]

# A and B are the 60th and 90th percentiles of the absolute 3-minute heart-rate slope
# measured over 304,237 minutes of REAL FitRec sessions, as a fraction of the reserve
# per minute. The original boundaries had no stated origin; these make the share of
# decisions in which the derivative term participates explicit by construction.
A_SLOPE, B_SLOPE = 0.0230, 0.0664
VAR_LIMIT = 0.20
WINDOW_MIN = 3
W = WINDOW_MIN + 1

HRR_ZONES = {
    "Very Light":   [0.00, 0.00, 0.26, 0.34],
    "Light":        [0.26, 0.34, 0.36, 0.44],
    "Moderate":     [0.36, 0.44, 0.56, 0.64],
    "Vigorous":     [0.56, 0.64, 0.86, 0.94],
    "Near Maximal": [0.86, 0.94, 1.00, 1.00],
}

_t = np.arange(W, dtype=float)
SLOPE_KERNEL = (_t - _t.mean()) / ((_t - _t.mean()) ** 2).sum()


def slope_series(y):
    """Causal least-squares slope, in units of `y` per sample, one value per sample.

    Causal matters: the controller cannot see the future, so the window must END at the
    current minute rather than be centred on it.
    """
    y = np.asarray(y, dtype=float)
    out = np.zeros(len(y))
    for i in range(1, len(y)):
        lo = max(0, i - (W - 1))
        seg = y[lo:i + 1]
        t = np.arange(len(seg), dtype=float)
        tc = t - t.mean()
        out[i] = float((tc * (seg - seg.mean())).sum() / (tc ** 2).sum())
    return out


class FuzzyController:
    """Two antecedents (%HRR zone, %HRR slope), one consequent (energy), three rules."""

    def __init__(self, a: float = A_SLOPE, b: float = B_SLOPE):
        self.a, self.b = a, b
        self.bpm_antecedent = ctrl.Antecedent(np.arange(0, 1.001, 0.005), "Normalized HRR")
        self.bpm_variation_antecedent = ctrl.Antecedent(
            np.arange(-VAR_LIMIT, VAR_LIMIT + 0.001, 0.001), "HRR Slope")
        self.energy_consequent = ctrl.Consequent(np.arange(-0.17, 1.18, 0.01), "Energy")

        for nombre, p in HRR_ZONES.items():
            self.bpm_antecedent[nombre] = fuzz.trapmf(self.bpm_antecedent.universe, p)

        u = self.bpm_variation_antecedent.universe
        self.bpm_variation_antecedent["Negative"] = fuzz.trapmf(u, [-VAR_LIMIT, -VAR_LIMIT, -self.b, -self.a])
        self.bpm_variation_antecedent["Zero"] = fuzz.trapmf(u, [-self.b, -self.a, self.a, self.b])
        self.bpm_variation_antecedent["Positive"] = fuzz.trapmf(u, [self.a, self.b, VAR_LIMIT, VAR_LIMIT])

        self.energy_consequent["Low"] = fuzz.trapmf(self.energy_consequent.universe, [-0.2, -0.2, 0.125, 0.375])
        self.energy_consequent["Medium"] = fuzz.trapmf(self.energy_consequent.universe, [0.125, 0.5, 0.5, 0.875])
        self.energy_consequent["High"] = fuzz.trapmf(self.energy_consequent.universe, [0.625, 0.875, 1.21, 1.21])
        self.energy_consequent.defuzzify_method = "centroid"

        z, v = self.bpm_antecedent, self.bpm_variation_antecedent
        rule1 = ctrl.Rule(antecedent=(z["Very Light"] |
                                      (z["Light"] & v["Negative"]) |
                                      (z["Light"] & v["Zero"]) |
                                      (z["Moderate"] & v["Negative"])),
                          consequent=self.energy_consequent["High"])
        rule2 = ctrl.Rule(antecedent=((z["Light"] & v["Positive"]) |
                                      (z["Moderate"] & v["Zero"]) |
                                      (z["Moderate"] & v["Positive"]) |
                                      (z["Vigorous"] & v["Negative"]) |
                                      (z["Vigorous"] & v["Zero"])),
                          consequent=self.energy_consequent["Medium"])
        rule3 = ctrl.Rule(antecedent=(z["Near Maximal"] |
                                      (z["Vigorous"] & v["Positive"])),
                          consequent=self.energy_consequent["Low"])
        self.energy_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([rule1, rule2, rule3]))

    def calculate_energy(self, hr, hr_slope, hr_rest, hr_max,
                         plot_consequent=False, plot_antecedent=False):
        """`hr` in bpm, `hr_slope` in bpm/min. Both normalised by the SAME reserve."""
        reserva = float(hr_max) - float(hr_rest)
        hrr = np.clip((float(hr) - float(hr_rest)) / reserva, 0.0, 1.0)
        slope = np.clip(float(hr_slope) / reserva, -VAR_LIMIT, VAR_LIMIT)
        self.energy_sim.input["Normalized HRR"] = hrr
        self.energy_sim.input["HRR Slope"] = slope
        self.energy_sim.compute()
        if plot_consequent:
            self.energy_consequent.view(sim=self.energy_sim)
        if plot_antecedent:
            self.bpm_antecedent.view(sim=self.energy_sim)
            self.bpm_variation_antecedent.view(sim=self.energy_sim)
        return float(np.clip(self.energy_sim.output["Energy"], 0.0, 1.0))

    def view_bpm_antecedent(self):
        self.bpm_antecedent.view()

    def view_bpm_variation_antecedent(self):
        self.bpm_variation_antecedent.view()

    def view_energy_consequent(self):
        self.energy_consequent.view()


class EnergyCalculator:
    """Walks a heart-rate series minute by minute and asks the controller for energy.

    `session_row` needs `HR_rest` and `HR_max`; the original took the subject's `Age`.
    """

    def __init__(self, session_row, heart_rates, fuzzy_controller=None, verbose=False):
        self.hr_rest = float(session_row["HR_rest"])
        self.hr_max = float(session_row["HR_max"])
        self.heart_rates = list(heart_rates)
        self.sesion_minute = 0
        self.verbose = verbose
        self.fuzzy_controller = fuzzy_controller or FuzzyController()

    def _slope(self, i):
        lo = max(0, i - (W - 1))
        y = np.asarray(self.heart_rates[lo:i + 1], dtype=float)
        if len(y) < 2:
            return 0.0
        t = np.arange(len(y), dtype=float)
        tc = t - t.mean()
        return float((tc * (y - y.mean())).sum() / (tc ** 2).sum())

    def calculate_energy(self, plot_consequent=False, plot_antecedent=False):
        if self.sesion_minute == 0:
            return 0.6                       # default energy for the first song
        if self.sesion_minute >= len(self.heart_rates):
            return -1                        # the session has ended
        hr = self.heart_rates[self.sesion_minute]
        slope = self._slope(self.sesion_minute)
        if self.verbose:
            hrr = (hr - self.hr_rest) / (self.hr_max - self.hr_rest)
            print(f"minuto {self.sesion_minute}: FC {hr:.0f} ({100 * hrr:.0f} %FCR), "
                  f"pendiente {slope:+.2f} ppm/min")
        return self.fuzzy_controller.calculate_energy(hr, slope, self.hr_rest, self.hr_max,
                                                      plot_consequent, plot_antecedent)

    def hrr(self, i=None):
        i = self.sesion_minute if i is None else i
        i = min(i, len(self.heart_rates) - 1)
        return (self.heart_rates[i] - self.hr_rest) / (self.hr_max - self.hr_rest)

    def pass_song_duration(self, song_duration=2):
        self.sesion_minute += int(song_duration)
        if self.sesion_minute >= len(self.heart_rates):
            return -1
        return self.sesion_minute

    def get_session_minute(self):
        return self.sesion_minute
