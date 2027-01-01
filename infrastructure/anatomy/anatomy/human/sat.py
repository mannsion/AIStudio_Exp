"""Subcutaneous fat by body site, as measured: the ultrasound series' site means by BMI class (BodyMetrix cohort, PMC11869708 in the
research notes) set the depots' amplitudes, with BMI read between the classes' centres. Sites the series did not measure hold a share
of a measured neighbour and are named as modelling values: the gluteal pad, the back, the chest, the calf."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

BMI_CENTRES = (21.7, 27.5, 33.0)  # normal, overweight, obese

MEASURED: dict[str, dict[str, tuple[float, float, float]]] = {
    # women's thigh, hip and triceps: the series gives the all-BMI means and the range across classes; the middle class is interpolated
    "female": {"abdomen": (17.48, 30.42, 45.00), "thigh": (16.0, 18.03, 24.0), "hip": (11.0, 15.79, 24.0), "triceps": (14.0, 17.57, 22.0)},
    "male": {"abdomen": (12.34, 22.19, 40.00), "thigh": (6.26, 8.94, 14.00), "chest": (5.02, 10.18, 17.58)},
}

# depot -> (measured site, share of it), per sex; every share other than 1 is a modelling value
FEMALE = {"abdominal_sub": ("abdomen", 1.05), "abdominal_supra": ("abdomen", 0.85), "flank": ("abdomen", 0.9), "back_lower": ("abdomen", 0.7), "back_upper": ("abdomen", 0.5),
          "gluteal": ("hip", 1.5), "trochanteric": ("hip", 1.15), "thigh_front": ("thigh", 0.95), "thigh_back": ("thigh", 1.05), "thigh_lateral": ("thigh", 1.0),
          "inner_thigh": ("thigh", 1.1), "upper_arm_back": ("triceps", 1.0), "upper_arm_front": ("triceps", 0.55), "forearm": ("triceps", 0.35), "pectoral": ("abdomen", 0.5),
          "shoulder": ("triceps", 0.4), "calf": ("thigh", 0.5), "shin": ("thigh", 0.15), "neck": ("triceps", 0.25)}
MALE = {"abdominal_sub": ("abdomen", 1.05), "abdominal_supra": ("abdomen", 0.85), "flank": ("abdomen", 0.9), "back_lower": ("abdomen", 0.85), "back_upper": ("abdomen", 0.75),
          "gluteal": ("hip", 1.5), "trochanteric": ("hip", 0.85), "thigh_front": ("thigh", 0.75), "thigh_back": ("thigh", 0.9), "thigh_lateral": ("thigh", 0.75),
          "inner_thigh": ("thigh", 0.85), "upper_arm_back": ("triceps", 1.25), "upper_arm_front": ("triceps", 0.85), "forearm": ("triceps", 0.6), "pectoral": ("abdomen", 0.75),
          "shoulder": ("triceps", 0.7), "calf": ("thigh", 0.75), "shin": ("thigh", 0.3), "neck": ("triceps", 0.4)}
MALE = {"abdominal_sub": ("abdomen", 1.05), "abdominal_supra": ("abdomen", 0.85), "flank": ("abdomen", 0.9), "back_lower": ("abdomen", 0.7), "back_upper": ("abdomen", 0.5),
          "gluteal": ("hip", 1.5), "trochanteric": ("hip", 1.15), "thigh_front": ("thigh", 0.95), "thigh_back": ("thigh", 1.05), "thigh_lateral": ("thigh", 1.0),
          "inner_thigh": ("thigh", 1.1), "upper_arm_back": ("triceps", 1.0), "upper_arm_front": ("triceps", 0.55), "forearm": ("triceps", 0.35), "pectoral": ("abdomen", 0.5),
          "shoulder": ("triceps", 0.4), "calf": ("thigh", 0.5), "shin": ("thigh", 0.15), "neck": ("triceps", 0.25)}
MALE = {"abdominal_sub": ("abdomen", 1.05), "abdominal_supra": ("abdomen", 0.9), "flank": ("abdomen", 1.1), "back_lower": ("abdomen", 0.75), "back_upper": ("abdomen", 0.55),
        "gluteal": ("thigh", 1.8), "trochanteric": ("thigh", 1.2), "thigh_front": ("thigh", 1.0), "thigh_back": ("thigh", 1.1), "thigh_lateral": ("thigh", 1.0), "inner_thigh": ("thigh", 1.0),
        "upper_arm_back": ("thigh", 1.0), "upper_arm_front": ("thigh", 0.6), "forearm": ("thigh", 0.5), "pectoral": ("chest", 1.0), "shoulder": ("chest", 0.7), "calf": ("thigh", 0.7),
        "shin": ("thigh", 0.25), "neck": ("chest", 0.5)}


def site_mm(sex: str, site: str, bmi: float) -> float:
    return float(np.interp(bmi, BMI_CENTRES, MEASURED[sex][site]))


def amplitudes(sex: str, bmi: float, base: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The plan's depot amplitudes with every measured depot replaced by its site's value at this BMI."""
    table = FEMALE if sex == "female" else MALE
    out = dict(base)
    for depot, value in base.items():
        if depot in table:
            site, share = table[depot]
            out[depot] = torch.as_tensor(site_mm(sex, site, bmi) * share, dtype=torch.as_tensor(value).dtype)
    return out
