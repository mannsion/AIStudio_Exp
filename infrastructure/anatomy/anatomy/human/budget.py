"""S0's tissue budget: what a body of this size is made of, so its parts add up to its mass.

Lower limb muscle: V = 47 m h + 1285 cm^3 per leg (Handsfield 2014 through Rajagopal 2016; m kg, h m). The other muscles keep the
plan's relative volumes. Adipose: lipid mass / 0.8 lipid share of adipose tissue / 0.9 kg/L, of which 87 % subcutaneous
(modelling split: the visceral share rises with age and mass). Every number that is not measured is named here so it can be
replaced: the volume shares of the non-limb muscles and the subcutaneous share.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

LOWER_GROUPS = {"thighs", "glutes", "calves", "feet"}
# The abdominal wall in the plan holds half of what MRI series report for its four muscles (recalled, to be replaced by Riem's table).
GROUP_FACTOR = {"core": 2.0}
LIPID_OF_ADIPOSE = 0.80
ADIPOSE_KG_PER_L = 0.90
SUBCUTANEOUS_SHARE = 0.87
SAMPLE_FAT = 0.20  # Handsfield's healthy adults, a modelling value


def cavity_l(*, body_l: float, muscle_l: float, subcutaneous_l: float, bone_l: float, skin_l: float) -> float:
    """What is left for the trunk's cavity once everything else is counted: the body's volume at whole-body density less its bones,
    muscles, subcutaneous fat and skin. The parts then add up to the mass by construction."""
    return body_l - muscle_l - subcutaneous_l - bone_l - skin_l


@dataclass(frozen=True)
class Budget:
    muscle_scale: dict[str, float]     # group -> factor on the plan's volume
    lower_limb_l: float                # both legs
    muscle_l: float                    # all muscles
    subcutaneous_l: float


def lower_limb_cm3(mass_kg: float, stature_m: float) -> float:
    """One leg's muscle volume (Handsfield 2014, Rajagopal 2016), for a body of the fat-free share its sample had."""
    return 47.0 * mass_kg * stature_m + 1285.0


def density_kg_l(bodyfat_pct: float) -> float:
    """Whole-body density from fat share (Siri 1961: %fat = 495 / D - 450)."""
    return 495.0 / (bodyfat_pct + 450.0)


ESSENTIAL_LIPID_SHARE = 1.3 / 60.0


def lung_air_l(sex: str, stature_mm: float, age: float) -> float:
    """The air in the chest at rest (functional residual capacity, ERS 1993): it takes up room in the trunk, and densitometry's body volume excludes it."""
    h = stature_mm / 1000.0
    return max(1.0, 2.34 * h + 0.009 * age - 1.09) if sex == "male" else max(1.0, 2.24 * h + 0.001 * age - 1.00)


def body_volume_l(mass_kg: float, bodyfat_pct: float) -> float:
    return mass_kg / density_kg_l(bodyfat_pct)


def budget(groups_l: Mapping[str, float], *, mass_kg: float, stature_mm: float, bodyfat_pct: float) -> Budget:
    """`groups_l`: the plan's muscle volume per group, litres."""
    # muscle follows the fat-free mass: the regression's mass is read at the sample's fat share, so fat alone grows no muscle
    lean_mass = mass_kg * (1.0 - bodyfat_pct / 100.0) / (1.0 - SAMPLE_FAT)
    legs = 2.0 * lower_limb_cm3(lean_mass, stature_mm / 1000.0) / 1000.0
    have = sum(v for g, v in groups_l.items() if g in LOWER_GROUPS)
    factor = legs / have if have > 0 else 1.0
    scale = {g: (factor if g in LOWER_GROUPS else GROUP_FACTOR.get(g, 1.0)) for g in groups_l}
    total = sum(v * scale[g] for g, v in groups_l.items())
    # storage lipid: marrow, nerve and cell membranes hold about 1.3 kg of a 60 kg body's lipid outside adipose tissue, and it is not fat under the skin
    lipid = max(0.0, mass_kg * bodyfat_pct / 100.0 - ESSENTIAL_LIPID_SHARE * mass_kg)
    adipose_l = lipid / LIPID_OF_ADIPOSE / ADIPOSE_KG_PER_L
    return Budget(scale, legs, total, adipose_l * SUBCUTANEOUS_SHARE)
