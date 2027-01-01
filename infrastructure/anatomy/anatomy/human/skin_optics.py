"""Two-layer spectral skin and its Monte Carlo solve (docs/peak-human.md section 1.2 and amendment B: our own two-layer Monte Carlo from
the published constants, fitted to Cycles' per-channel albedo and radius; no model from anyone else).

The model: an epidermis of thickness t over a semi-infinite dermis, one refractive index (1.4) through both, a smooth air boundary
(Fresnel). The epidermis absorbs with melanin (volume fraction f_mel of melanosomes, eumelanin share phi_eu) over the skin baseline,
the dermis with blood (volume fraction f_blood of whole blood at 150 g/L, oxygenation so2) over the same baseline. Both layers
scatter alike (reduced coefficient `mu_s'` and anisotropy `g` as functions of wavelength; Jacques' epidermis = dermis), so the walk
does not depend on the chromophores: one absorption-free ("white") random walk per wavelength on the GPU records where every exiting
photon left, its direction and its path length in depth bands; any absorption is then Beer-Lambert reweighting of those paths. That is
what makes a look-up table over melanin, blood, oxygenation and epidermal thickness cheap: the walk runs once per wavelength.

`build_lut` runs the walks and the reweighting and keeps per grid point the spectral diffuse reflectance, the Cycles-facing albedo
(linear sRGB under D65) and the per-channel transport coefficient sigma_tr (the decay rate of r^2 R(r) over 1 to 5 mm, the far field
of the dipole Weyrich fitted). `LUT.lookup` interpolates it per texel. `to_cycles` turns albedo and sigma_tr into Principled BSDF
Random Walk (Skin) inputs with the table `CYCLES` (measured by pipeline/human_render.py's calibration). `check_targets` compares the
model with Weyrich 2006's cheek transport coefficients and Xiao 2017's CIELAB.

Constants and where they come from: melanosome absorption 6.6e11 lambda^-3.33 cm^-1 and the skin baseline 0.244 + 85.3 exp(-(lambda-154)/66.2)
cm^-1 (Jacques, omlc.org/news/jan98/skinoptics.html); pheomelanin 2.9e15 lambda^-4.75 (Aliaga et al. 2022, as an alternative absorber, not
a model: the constants only); haemoglobin extinction of Prahl's compilation (omlc.org/spectra/hemoglobin/summary.html, 2 nm, whole blood
150 g/L, 64500 g/mol); g = 0.62 + 0.29e-3 lambda; n = 1.4. The scattering law a (f_ray (l/500)^-4 + (1-f_ray)(l/500)^-b) is refitted to
SCAPIS' in-vivo reduced scattering (PMC10704088: 3.22, 2.32, 1.99, 1.20 mm^-1 at 475, 550, 600, 850 nm), because Jacques' values are
1.6-1.8 times higher in the blue-green. Bilirubin and carotene are left out (no spectra in hand). Lengths are millimetres.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

WAVELENGTHS = np.arange(400.0, 701.0, 10.0)
N_TISSUE = 1.4
F0 = ((N_TISSUE - 1.0) / (N_TISSUE + 1.0)) ** 2
HB_G_PER_L = 150.0
HB_MOLAR_MASS = 64500.0
DEPTH_EDGES_MM = (0.03, 0.06, 0.10, 0.15)  # the walk's depth bands; the epidermal thicknesses of the table are these
LMAX_MM = 400.0  # a photon that has travelled this far is dropped (exp(-0.0266 mm^-1 x 400 mm) = 2e-5 of its weight in the clearest band)
R_EDGES_MM = np.geomspace(0.02, 12.0, 49)
SIGMA_FIT_MM = (1.0, 5.0)
SCAPIS = {475.0: 3.22, 550.0: 2.32, 600.0: 1.99, 850.0: 1.20}  # reduced scattering, mm^-1

# the grid of the table
MELANIN = np.array([0.004, 0.01, 0.03, 0.06, 0.11, 0.17, 0.25, 0.34, 0.43])  # melanosome volume fraction of the epidermis
BLOOD = np.array([0.002, 0.004, 0.008, 0.015, 0.03, 0.06])  # blood volume fraction of the dermis
SO2 = np.array([0.4, 0.6, 0.8, 0.95])
THICKNESS = np.array(DEPTH_EDGES_MM)  # mm

# Prahl's compilation, molar extinction (cm^-1/M), 400 to 700 nm every 2 nm
_HBO2 = np.array([
    266232, 284224, 308716, 354208, 422320, 466840, 500200, 524280, 521880, 515520, 480360, 431880, 376236, 326032, 283112, 246072, 214120, 165332,
    132820, 119140, 102580, 92780, 81444, 76324, 67044, 62816, 58864, 53552, 49496, 47496, 44480, 41320, 39807.2, 37073.2, 34870.8, 33209.2, 31620,
    30113.6, 28850.8, 27718, 26629.2, 25701.6, 25180.4, 24669.6, 24174.8, 23684.4, 23086.8, 22457.6, 21850.4, 21260, 20932.8, 20596.4, 20418, 19946,
    19996, 20035.2, 20150.4, 20429.2, 21001.6, 22509.6, 24202.4, 26450.4, 29269.2, 32496.4, 35990, 39956.8, 43876, 46924, 49752, 51712, 53236, 53292,
    52096, 49868, 46660, 43016, 39675.2, 36815.2, 34476.8, 33456, 32613.2, 32620, 33915.6, 36495.2, 40172, 44496, 49172, 53308, 55540, 54728, 50104,
    43304, 34639.6, 26600.4, 19763.2, 14400.8, 10468.4, 7678.8, 5683.6, 4504.4, 3200, 2664, 2128, 1789.2, 1647.6, 1506, 1364.4, 1222.8, 1110, 1026,
    942, 858, 774, 707.6, 658.8, 610, 561.2, 512.4, 478.8, 460.4, 442, 423.6, 405.2, 390.4, 379.2, 368, 356.8, 345.6, 335.2, 325.6, 319.6, 314, 308.4,
    302.8, 298, 294, 290, 285.6, 282, 279.2, 277.6, 276, 274.4, 272.8, 274.4, 276, 277.6, 279.2, 282, 286, 290,
])
_HB = np.array([
    223296, 236188, 253368, 270548, 287356, 303956, 321344, 342596, 363848, 385680, 407560, 429880, 461200, 481840, 500840, 528600, 552160, 552160,
    547040, 501560, 413280, 363240, 282724, 237224, 173320, 103292, 62640, 36170, 30698.8, 25886.4, 23388.8, 20891.2, 19260.8, 18142.4, 17025.6,
    16156.4, 15310, 15048.4, 14792.8, 14657.2, 14550, 14881.2, 15212.4, 15543.6, 15898, 16684, 17469.6, 18255.6, 19041.2, 19891.2, 20862, 21832.8,
    22803.6, 23774.4, 24745.2, 25773.6, 26936.8, 28100, 29263.2, 30426.4, 31589.6, 32851.2, 34397.6, 35944, 37490, 39036.4, 40584, 42088, 43592,
    45092, 46592, 48148, 49708, 51268, 52496, 53412, 54080, 54520, 54540, 54164, 53788, 52276, 50572, 48828, 46948, 45072, 43340, 41716, 40092,
    38467.6, 37020, 35676.4, 34332.8, 32851.6, 31075.2, 28324.4, 25470, 22574.8, 19800, 17058.4, 14677.2, 13622.4, 12567.6, 11513.2, 10477.6, 9443.6,
    8591.2, 7762, 7344.8, 6927.2, 6509.6, 6193.2, 5906.8, 5620, 5366.8, 5148.8, 4930.8, 4730.8, 4602.4, 4473.6, 4345.2, 4216.8, 4088.4, 3965.08,
    3857.6, 3750.12, 3642.64, 3535.16, 3427.68, 3320.2, 3226.56, 3140.28, 3053.96, 2967.68, 2881.4, 2795.12, 2708.84, 2627.64, 2554.4, 2481.16,
    2407.92, 2334.68, 2261.48, 2188.24, 2115, 2051.96, 2000.48, 1949.04, 1897.56, 1846.08, 1794.28,
])



def _binned(table: np.ndarray, wl: np.ndarray) -> np.ndarray:
    """The 2 nm table averaged over each wavelength's +-5 nm (the walk's grid is 10 nm: no aliasing of the 577 nm peak)."""
    grid = np.arange(400.0, 701.0, 2.0)
    return np.array([table[(grid >= w - 5.0) & (grid <= w + 5.0)].mean() for w in wl])


def _lobe(w: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    return np.exp(-0.5 * ((w - mu) / np.where(w < mu, s1, s2)) ** 2)


def cmf(wl: np.ndarray) -> np.ndarray:
    """CIE 1931 2 degree colour matching functions (Wyman, Sloan and Shirley 2013 multi-lobe fit), (len, 3)."""
    x = 1.056 * _lobe(wl, 599.8, 37.9, 31.0) + 0.362 * _lobe(wl, 442.0, 16.0, 26.7) - 0.065 * _lobe(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(wl, 568.8, 46.9, 40.5) + 0.286 * _lobe(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(wl, 437.0, 11.8, 36.0) + 0.681 * _lobe(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


D65 = np.array([82.75, 91.49, 93.43, 86.68, 104.86, 117.01, 117.81, 114.86, 115.92, 108.81, 109.35, 107.80, 104.79, 107.69, 104.41, 104.05, 100.00,
                96.33, 95.79, 88.69, 90.01, 89.60, 87.70, 83.29, 83.70, 80.03, 80.21, 82.28, 78.28, 69.72, 71.61])
XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
D65_WHITE = np.array([0.95047, 1.0, 1.08883])


def _channel_weights() -> np.ndarray:
    """(3, len(WAVELENGTHS)): each linear sRGB channel's weight over wavelength under D65 (the colour matching functions through the
    sRGB matrix, negative lobes clipped); a spectrum's channel value is `weights @ spectrum`, a perfect reflector gives 1."""
    m = XYZ_TO_RGB @ (cmf(WAVELENGTHS) * D65[:, None]).T
    m = np.clip(m, 0.0, None)
    return m / m.sum(axis=1, keepdims=True)


def rgb_of(spectrum: np.ndarray) -> np.ndarray:
    """Linear sRGB (D65 white = 1) of reflectance spectra (..., len(WAVELENGTHS)): tristimulus, then the matrix (exact for white)."""
    w = D65[:, None] * cmf(WAVELENGTHS)
    white = w.sum(axis=0)
    xyz = (spectrum @ w) / white[1]
    return (xyz @ XYZ_TO_RGB.T) / (D65_WHITE @ XYZ_TO_RGB.T)


def lab_of(spectrum: np.ndarray) -> np.ndarray:
    """CIELAB (D65, 2 degrees) of reflectance spectra (..., len(WAVELENGTHS))."""
    w = D65[:, None] * cmf(WAVELENGTHS)
    white = w.sum(axis=0)
    xyz = (spectrum @ w) / white[1] * D65_WHITE[1] / D65_WHITE[1]
    t = xyz / (white / white[1] * D65_WHITE[1])
    f = np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


# ------------------------------------------------------------------------------------------------------------------ absorption

def mu_melanin(wl: np.ndarray, phi_eu: float = 1.0) -> np.ndarray:
    """One melanosome's absorption (cm^-1): eumelanin and pheomelanin mixed by the eumelanin share."""
    return phi_eu * 6.6e11 * wl ** -3.33 + (1.0 - phi_eu) * 2.9e15 * wl ** -4.75


def mu_base(wl: np.ndarray) -> np.ndarray:
    return 0.244 + 85.3 * np.exp(-(wl - 154.0) / 66.2)


def mu_blood(wl: np.ndarray, so2: np.ndarray | float) -> np.ndarray:
    """Whole blood's absorption (cm^-1), shape (..., len(wl))."""
    so2 = np.asarray(so2, np.float64)[..., None]
    eps = so2 * _binned(_HBO2, wl) + (1.0 - so2) * _binned(_HB, wl)
    return eps * math.log(10.0) * HB_G_PER_L / HB_MOLAR_MASS


def mu_a_epidermis(f_mel, phi_eu: float = 1.0, wl: np.ndarray = WAVELENGTHS) -> np.ndarray:
    """mm^-1, shape (..., len(wl))."""
    f = np.asarray(f_mel, np.float64)[..., None]
    return (f * mu_melanin(wl, phi_eu) + (1.0 - f) * mu_base(wl)) / 10.0


def mu_a_dermis(f_blood, so2, wl: np.ndarray = WAVELENGTHS) -> np.ndarray:
    f = np.asarray(f_blood, np.float64)[..., None]
    return (f * mu_blood(wl, so2) + (1.0 - f) * mu_base(wl)) / 10.0


@dataclass
class Scattering:
    a: float = 36.4      # cm^-1 at 500 nm
    f_ray: float = 0.48
    b_mie: float = 0.22

    def reduced(self, wl: np.ndarray) -> np.ndarray:
        """mu_s' in mm^-1."""
        return self.a * (self.f_ray * (wl / 500.0) ** -4 + (1.0 - self.f_ray) * (wl / 500.0) ** -self.b_mie) / 10.0


def anisotropy(wl: np.ndarray) -> np.ndarray:
    return 0.62 + 0.29e-3 * wl


def fit_scattering() -> tuple[Scattering, float]:
    """The scattering law fitted to SCAPIS' reduced scattering at 475, 550, 600 and 850 nm (relative least squares); the worst relative error."""
    from scipy.optimize import least_squares
    wl = np.array(list(SCAPIS))
    target = np.array(list(SCAPIS.values()))
    def res(p):
        return Scattering(p[0], min(max(p[1], 0.0), 1.0), p[2]).reduced(wl) / target - 1.0
    sol = least_squares(res, [36.4, 0.48, 0.22], bounds=([5, 0, 0], [80, 1, 3]))
    s = Scattering(float(sol.x[0]), float(sol.x[1]), float(sol.x[2]))
    return s, float(np.abs(s.reduced(wl) / target - 1.0).max())


# ---------------------------------------------------------------------------------------------------------------------- the walk

@dataclass
class Photons:
    """The absorption-free walk's exits at one wavelength: for each photon that left the skin, where (radius in mm), how (external
    direction cosine), the weight it entered with and its path length in each depth band (mm); `emitted` is how many started."""
    r: torch.Tensor
    mu: torch.Tensor
    w0: torch.Tensor
    bands: torch.Tensor
    emitted: int


def _fresnel(cos_i: torch.Tensor, n1: float, n2: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpolarized Fresnel reflectance of a ray at cosine cos_i going from index n1 to n2, and the transmitted cosine."""
    sin_t = n1 / n2 * torch.sqrt(torch.clamp(1.0 - cos_i * cos_i, min=0.0))
    tir = sin_t >= 1.0
    cos_t = torch.sqrt(torch.clamp(1.0 - sin_t * sin_t, min=0.0))
    rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t + 1e-12)) ** 2
    rp = ((n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t + 1e-12)) ** 2
    return torch.where(tir, torch.ones_like(rs), 0.5 * (rs + rp)), cos_t


def walk(mu_s: float, g: float, photons: int, *, incidence: str = "normal", seed: int = 0, device: str | torch.device = "cuda", chunk: int = 1 << 20,
         on_steps=None) -> Photons:
    """An absorption-free random walk of `photons` photons in a semi-infinite scatterer (scattering coefficient `mu_s` mm^-1, Henyey-
    Greenstein `g`, index N_TISSUE under air), launched at the origin straight down ("normal") or cosine-distributed outside
    ("cosine", the diffuse illumination a Cycles albedo is for). The edges of the depth bands are DEPTH_EDGES_MM."""
    dev = torch.device(device)
    gen = torch.Generator(dev)
    gen.manual_seed(seed)
    edges = torch.tensor((0.0, *DEPTH_EDGES_MM, 1e9), device=dev)
    out_r, out_mu, out_w, out_b = [], [], [], []
    done = 0
    steps_total = 0
    while done < photons:
        n = min(chunk, photons - done)
        done += n
        x = torch.zeros(n, device=dev)
        y = torch.zeros(n, device=dev)
        z = torch.zeros(n, device=dev)
        if incidence == "normal":
            ux, uy, uz = torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.ones(n, device=dev)
            w0 = torch.full((n,), 1.0 - F0, device=dev)
        else:
            cos_e = torch.sqrt(torch.rand(n, device=dev, generator=gen))
            r_in, cos_t = _fresnel(cos_e, 1.0, N_TISSUE)
            sin_t = torch.sqrt(torch.clamp(1.0 - cos_t * cos_t, min=0.0))
            phi = 2 * math.pi * torch.rand(n, device=dev, generator=gen)
            ux, uy, uz = sin_t * torch.cos(phi), sin_t * torch.sin(phi), cos_t
            w0 = 1.0 - r_in
        L = torch.zeros(n, len(edges) - 1, device=dev)
        total = torch.zeros(n, device=dev)
        alive = torch.arange(n, device=dev)
        steps = 0
        while alive.numel() > 0:
            steps += 1
            m = alive.numel()
            s = -torch.log(torch.rand(m, device=dev, generator=gen).clamp_min(1e-12)) / mu_s
            z0, uzz = z[alive], uz[alive]
            hit = (z0 + s * uzz) < 0.0
            d = torch.where(hit, -z0 / uzz.clamp(max=-1e-12), s)
            z1 = z0 + d * uzz
            lo, hi = torch.minimum(z0, z1), torch.maximum(z0, z1)
            span = (hi - lo).clamp_min(1e-9)
            overlap = (torch.minimum(hi[:, None], edges[None, 1:]) - torch.maximum(lo[:, None], edges[None, :-1])).clamp_min(0.0)
            flat = (hi - lo) < 1e-9
            share = torch.where(flat[:, None], ((z0[:, None] >= edges[None, :-1]) & (z0[:, None] < edges[None, 1:])).float(), overlap / span[:, None])
            L[alive] += d[:, None] * share
            total[alive] += d
            x[alive] += d * ux[alive]
            y[alive] += d * uy[alive]
            z[alive] = torch.where(hit, torch.zeros_like(z1), z1)
            keep = torch.ones(m, dtype=torch.bool, device=dev)
            if hit.any():
                h = alive[hit]
                cos_i = -uz[h]
                refl, cos_t = _fresnel(cos_i, N_TISSUE, 1.0)
                reflect = torch.rand(h.numel(), device=dev, generator=gen) < refl
                uz[h] = torch.where(reflect, -uz[h], uz[h])
                leave = ~reflect
                if leave.any():
                    e = h[leave]
                    out_r.append(torch.sqrt(x[e] ** 2 + y[e] ** 2))
                    out_mu.append(cos_t[leave])
                    out_w.append(w0[e])
                    out_b.append(L[e])
                    keep[hit.nonzero(as_tuple=True)[0][leave]] = False
            over = total[alive] > LMAX_MM
            keep &= ~over
            scatter_here = ~hit[keep]  # a photon that reflected at the surface keeps its mirrored direction; the others met a scatterer
            alive = alive[keep]
            if alive.numel() == 0:
                break
            pool = alive
            alive = pool[scatter_here]
            m = alive.numel()
            if m == 0:
                alive = pool
                continue
            if g == 0.0:
                cos_s = 2.0 * torch.rand(m, device=dev, generator=gen) - 1.0
            else:
                q = (1.0 - g * g) / (1.0 - g + 2.0 * g * torch.rand(m, device=dev, generator=gen))
                cos_s = (1.0 + g * g - q * q) / (2.0 * g)
            sin_s = torch.sqrt(torch.clamp(1.0 - cos_s * cos_s, min=0.0))
            phi = 2 * math.pi * torch.rand(m, device=dev, generator=gen)
            a, b, c = ux[alive], uy[alive], uz[alive]
            sa, ca = torch.sin(phi), torch.cos(phi)
            den = torch.sqrt(torch.clamp(1.0 - c * c, min=0.0))
            polar = den < 1e-6
            nx = torch.where(polar, sin_s * ca, sin_s * (a * c * ca - b * sa) / den.clamp_min(1e-6) + a * cos_s)
            ny = torch.where(polar, sin_s * sa, sin_s * (b * c * ca + a * sa) / den.clamp_min(1e-6) + b * cos_s)
            nz = torch.where(polar, torch.sign(c) * cos_s, -sin_s * ca * den + c * cos_s)
            norm = torch.sqrt(nx * nx + ny * ny + nz * nz)
            ux[alive], uy[alive], uz[alive] = nx / norm, ny / norm, nz / norm
            alive = pool
        steps_total = max(steps_total, steps)
    cat = lambda v: torch.cat(v) if v else torch.zeros(0, device=dev)
    return Photons(cat(out_r), cat(out_mu), cat(out_w), torch.cat(out_b) if out_b else torch.zeros(0, len(edges) - 1, device=dev), photons)


# ------------------------------------------------------------------------------------------------------------------ the table

@dataclass
class LUT:
    melanin: np.ndarray
    blood: np.ndarray
    so2: np.ndarray
    thickness: np.ndarray
    spectrum: np.ndarray      # (m, b, o, t, L) diffuse reflectance, normal incidence, specular excluded
    albedo_rgb: np.ndarray    # (m, b, o, t, 3) linear sRGB of the diffuse-illumination reflectance (Cycles' Base Color)
    sigma_tr: np.ndarray      # (m, b, o, t, 3) mm^-1 per channel
    scattering: Scattering
    seconds: float = 0.0
    photons: int = 0
    profile: np.ndarray | None = None   # (m, b, o, t, 3, bins) exits per emitted photon in the annuli of R_EDGES_MM, per channel
    info: dict = field(default_factory=dict)

    def save(self, path) -> None:
        np.savez_compressed(path, melanin=self.melanin, blood=self.blood, so2=self.so2, thickness=self.thickness, spectrum=self.spectrum.astype(np.float32),
                            albedo_rgb=self.albedo_rgb, sigma_tr=self.sigma_tr, scattering=np.array([self.scattering.a, self.scattering.f_ray, self.scattering.b_mie]),
                            run=np.array([self.seconds, self.photons]), profile=self.profile.astype(np.float32) if self.profile is not None else np.zeros(0))

    @staticmethod
    def load(path) -> "LUT":
        d = np.load(path)
        return LUT(d["melanin"], d["blood"], d["so2"], d["thickness"], d["spectrum"].astype(np.float64), d["albedo_rgb"], d["sigma_tr"], Scattering(*d["scattering"]),
                   float(d["run"][0]), int(d["run"][1]), d["profile"].astype(np.float64) if d["profile"].size else None)

    def spread_rgb(self, melanin, blood, so2, thickness) -> np.ndarray:
        """The profile spread (mm) per channel at a point (interpolated from the stored profiles' spreads)."""
        return self.lookup(melanin, blood, so2, thickness, field_name="spread")

    @property
    def spread(self) -> np.ndarray:
        if self.profile is None:
            raise ValueError("This table holds no radial profiles")
        if not hasattr(self, "_spread"):
            centres = np.sqrt(R_EDGES_MM[:-1] * R_EDGES_MM[1:])
            self._spread = profile_spread(self.profile, centres, R_EDGES_MM)
        return self._spread

    def _axes(self):
        return (np.cbrt(self.melanin), np.log(self.blood), self.so2, self.thickness)

    def lookup(self, melanin, blood, so2, thickness, *, field_name: str = "albedo_rgb") -> np.ndarray:
        """Multilinear interpolation in (cbrt melanin, log blood, so2, thickness); arrays broadcast; returns (..., channels)."""
        arrays = np.broadcast_arrays(*(np.asarray(a, np.float64) for a in (melanin, blood, so2, thickness)))
        shape = arrays[0].shape
        coords = [np.cbrt(np.clip(arrays[0], self.melanin[0], self.melanin[-1])), np.log(np.clip(arrays[1], self.blood[0], self.blood[-1])),
                  np.clip(arrays[2], self.so2[0], self.so2[-1]), np.clip(arrays[3], self.thickness[0], self.thickness[-1])]
        axes = self._axes()
        table = getattr(self, field_name)
        idx, frac = [], []
        for c, ax in zip(coords, axes):
            i = np.clip(np.searchsorted(ax, c.ravel(), side="right") - 1, 0, len(ax) - 2)
            idx.append(i)
            frac.append((c.ravel() - ax[i]) / (ax[i + 1] - ax[i]))
        out = np.zeros((idx[0].size, table.shape[-1]))
        for corner in range(16):
            weight = np.ones(idx[0].size)
            sel = []
            for k in range(4):
                bit = (corner >> k) & 1
                sel.append(idx[k] + bit)
                weight = weight * (frac[k] if bit else 1.0 - frac[k])
            out += weight[:, None] * table[sel[0], sel[1], sel[2], sel[3]]
        return out.reshape(*shape, table.shape[-1])


def _profile_sigma(hist: np.ndarray) -> np.ndarray:
    """sigma_tr of radial exit histograms (..., bins): minus the slope of ln(r^2 R) over SIGMA_FIT_MM, R the exits per annulus area."""
    centres = np.sqrt(R_EDGES_MM[:-1] * R_EDGES_MM[1:])
    area = np.pi * (R_EDGES_MM[1:] ** 2 - R_EDGES_MM[:-1] ** 2)
    use = (centres >= SIGMA_FIT_MM[0]) & (centres <= SIGMA_FIT_MM[1])
    y = np.log(np.maximum(hist[..., use] / area[use], 1e-30) * centres[use] ** 2)
    x = centres[use]
    xm, ym = x.mean(), y.mean(axis=-1, keepdims=True)
    return -((x - xm) * (y - ym)).sum(axis=-1) / ((x - xm) ** 2).sum()


SPREAD_MM = (0.3, 10.0)


def profile_spread(hist: np.ndarray, centres: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The mean distance (mm) from the light's entry of the light that leaves between SPREAD_MM, over exit histograms (..., bins): the width of the
    subsurface blur, the statistic the Cycles radius is matched on (a window slope is not stable for Cycles' profile at large radii)."""
    use = (centres >= SPREAD_MM[0]) & (centres <= SPREAD_MM[1])
    w = np.maximum(hist[..., use], 0.0)
    return (w * centres[use]).sum(axis=-1) / np.maximum(w.sum(axis=-1), 1e-30)


def build_lut(*, photons: int = 1 << 20, scattering: Scattering | None = None, phi_eu: float = 1.0, device: str = "cuda", seed: int = 1,
              progress=None) -> LUT:
    """Runs the walks (normal incidence for the profile, cosine for the albedo) over the wavelength grid and reweights them over the table's grid."""
    t0 = time.time()
    sc = scattering or fit_scattering()[0]
    dev = torch.device(device)
    mu_s_prime = sc.reduced(WAVELENGTHS)
    g = anisotropy(WAVELENGTHS)
    m_n, b_n, o_n, t_n = len(MELANIN), len(BLOOD), len(SO2), len(THICKNESS)
    mm, bb, oo = np.meshgrid(MELANIN, BLOOD, SO2, indexing="ij")
    epi = mu_a_epidermis(mm.ravel(), phi_eu)    # (c, L) with c = m*b*o (the epidermis does not depend on blood: kept per combo for a flat loop)
    der = mu_a_dermis(bb.ravel(), oo.ravel())
    combos = m_n * b_n * o_n
    spectrum = np.zeros((combos, t_n, len(WAVELENGTHS)))
    diffuse = np.zeros_like(spectrum)
    hist_c = np.zeros((combos, t_n, 3, len(R_EDGES_MM) - 1))
    cw = _channel_weights()
    redges = torch.tensor(R_EDGES_MM, device=dev, dtype=torch.float32)
    for li, wl in enumerate(WAVELENGTHS):
        mu_s = float(mu_s_prime[li] / (1.0 - g[li]))
        for kind, store in (("normal", spectrum), ("cosine", diffuse)):
            ph = walk(mu_s, float(g[li]), photons, incidence=kind, seed=seed + li, device=dev)
            cum = torch.cumsum(ph.bands, dim=1)
            total = ph.bands.sum(dim=1)
            binidx = torch.bucketize(ph.r, redges) - 1
            valid = (binidx >= 0) & (binidx < len(R_EDGES_MM) - 1)
            onehot = torch.zeros(ph.r.numel(), len(R_EDGES_MM) - 1, device=dev)
            onehot[valid.nonzero(as_tuple=True)[0], binidx[valid]] = 1.0
            for ti in range(t_n):
                Le = cum[:, ti]
                Ld = total - Le
                for c0 in range(0, combos, 48):
                    c1 = min(c0 + 48, combos)
                    ae = torch.tensor(epi[c0:c1, li], device=dev, dtype=torch.float32)
                    ad = torch.tensor(der[c0:c1, li], device=dev, dtype=torch.float32)
                    W = torch.exp(-(ae[:, None] * Le[None] + ad[:, None] * Ld[None])) * ph.w0[None]
                    store[c0:c1, ti, li] = (W.sum(dim=1) / ph.emitted).cpu().numpy()
                    if kind == "normal":
                        H = (W @ onehot).cpu().numpy() / ph.emitted  # (c, bins)
                        for ch in range(3):
                            hist_c[c0:c1, ti, ch] += cw[ch, li] * H
            del ph, cum, total, onehot
        if progress:
            progress(li + 1, len(WAVELENGTHS), time.time() - t0)
    # combos were ordered (m, b, o) with t after them
    spec = spectrum.reshape(m_n, b_n, o_n, t_n, len(WAVELENGTHS))
    dif = diffuse.reshape(m_n, b_n, o_n, t_n, len(WAVELENGTHS))
    albedo = rgb_of(dif)
    profile = hist_c.reshape(m_n, b_n, o_n, t_n, 3, -1)
    return LUT(MELANIN, BLOOD, SO2, THICKNESS, spec, albedo, _profile_sigma(profile), sc, time.time() - t0, photons, profile)


# ------------------------------------------------------------------------------------------------------------------------ targets

# Weyrich 2006, 149 faces: mean sigma_tr per channel (mm^-1) and its variance across subjects
WEYRICH = {"cheek": ([0.5572, 0.9751, 1.5494], [0.1727, 0.2089, 0.1881]), "forehead": ([0.5443, 0.9831, 1.5499], [None] * 3)}
# Xiao 2017, 960 faces: CIELAB mean (SD) by group and site
XIAO = {
    "caucasian_forehead": ((59.2, 11.6, 15.1), (5.1, 2.8, 2.3)),
    "caucasian_cheek": ((59.6, 11.8, 14.6), (5.5, 3.1, 2.6)),
    "chinese_cheek": ((58.9, 11.4, 14.2), (3.1, 2.1, 1.5)),
    "kurdish_cheek": ((58.0, 11.7, 15.8), (4.4, 2.3, 2.1)),
    "thai_cheek": ((60.7, 10.5, 17.2), (4.0, 2.3, 2.1)),
}


def _delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1)


def fit_site(lut: LUT, lab: Sequence[float], sigma_tr: Sequence[float] | None = None, *, sigma_weight: float = 1.0,
             bounds: dict[str, tuple[float, float]] | None = None, starts: int = 48, seed: int = 0) -> dict:
    """The table point (melanin, blood, so2, thickness) closest to a site's measured colour (CIELAB under D65, 2 degrees, of the
    diffuse-illumination reflectance) and, when given, its transport coefficients (relative error per channel, weighted by
    `sigma_weight` against the colour's Delta E in 10 units). Returns the parameters, the colour and sigma_tr the table gives there and the errors."""
    from scipy.optimize import minimize
    full = {"melanin": (lut.melanin[0], lut.melanin[-1]), "blood": (lut.blood[0], lut.blood[-1]), "so2": (lut.so2[0], lut.so2[-1]), "thickness": (lut.thickness[0], lut.thickness[-1])}
    full.update(bounds or {})
    lo = np.array([full[k][0] for k in full])
    hi = np.array([full[k][1] for k in full])
    lab = np.asarray(lab, float)
    target = None if sigma_tr is None else np.asarray(sigma_tr, float)

    def model(x):
        m, b, o, t = x
        spec = lut.lookup(m, b, o, t, field_name="spectrum")
        L = lab_of(np.asarray(spec))  # spectrum is normal incidence; colour measurements are d/8: close, see the notes
        s = lut.lookup(m, b, o, t, field_name="sigma_tr")
        return L, s

    def cost(u):
        x = lo + (hi - lo) * np.clip(u, 0.0, 1.0)
        L, s = model(x)
        c = (_delta_e(L, lab) / 10.0) ** 2
        if target is not None:
            c = c + sigma_weight * np.sum((s / target - 1.0) ** 2)
        return float(c)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        r = minimize(cost, rng.random(4), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    x = lo + (hi - lo) * np.clip(best.x, 0.0, 1.0)
    L, s = model(x)
    return {"melanin": float(x[0]), "blood": float(x[1]), "so2": float(x[2]), "thickness": float(x[3]), "lab": L.tolist(), "sigma_tr": s.tolist(),
            "delta_e": float(_delta_e(L, lab)), "sigma_rel_error": None if target is None else (s / target - 1.0).tolist()}


def check_targets(lut: LUT) -> dict:
    """The model against the measurements: for Weyrich's cheek and forehead the transport coefficients alone (what the best table point is, and
    how far its colour is from Xiao's mean), for each of Xiao's groups the colour alone, then both at once on the cheek (the compromise)."""
    out: dict = {"colour_only": {}, "sigma_only": {}, "both": {}}
    for name, (lab, sd) in XIAO.items():
        out["colour_only"][name] = fit_site(lut, lab, None)
        out["colour_only"][name]["lab_target"] = list(lab)
        out["colour_only"][name]["sd"] = list(sd)
    # sigma only: the colour is free, so fit with the colour weighted nearly away
    for site, (target, _) in WEYRICH.items():
        lab = XIAO["caucasian_" + site][0]
        r = fit_site(lut, lab, target, sigma_weight=1e3)
        r["target"] = list(target)
        out["sigma_only"][site] = r
        out["both"][site] = fit_site(lut, lab, target, sigma_weight=1.0)
        out["both"][site]["target"] = list(target)
        out["both"][site]["lab_target"] = list(lab)
    return out


# ------------------------------------------------------------------------------------------------------------------------ Cycles

@dataclass
class CyclesTable:
    """Cycles' Random Walk (Skin) as measured by `pipeline/human_render.py: calibrate_cycles` (Blender 5.2): the albedo it gives for a Base
    Color under uniform light (`base` -> `albedo`) and, per Base Color, the spread (`profile_spread`) of a pencil of light for each Radius in
    millimetres (`spread[base, radius]`)."""
    base: np.ndarray
    albedo: np.ndarray
    radii: np.ndarray
    base_spread: np.ndarray   # the Base Colors the pencil was measured at
    spread: np.ndarray        # (len(base_spread), len(radii)) mm
    version: str = ""

    @staticmethod
    def from_measurement(result: dict, version: str = "") -> "CyclesTable":
        furnace = np.array(sorted(result["furnace"]))
        # the reading must be monotone in the Base Color to be inverted (low-sample noise at the top of the range)
        furnace[:, 1] = np.maximum.accumulate(furnace[:, 1])
        points: dict[tuple[float, float], list[float]] = {}
        for profile in result["profiles"]:
            r = np.array(profile["r_mm"])
            q = math.sqrt(r[1] / r[0])
            edges = np.r_[r / q, r[-1] * q]
            area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
            for ch in range(3):
                hist = np.array(profile["mean"][ch]) * area  # the mean pixel value of an annulus is per area
                points.setdefault((profile["albedo"][ch], profile["radius"][ch]), []).append(float(profile_spread(hist, r, edges)))
        bases = np.array(sorted({k[0] for k in points}))
        radii = np.array(sorted({k[1] for k in points}))
        spread = np.full((len(bases), len(radii)), np.nan)
        for (a, rad), v in points.items():
            spread[int(np.argmin(abs(bases - a))), int(np.argmin(abs(radii - rad)))] = float(np.mean(v))
        return CyclesTable(furnace[:, 0], furnace[:, 1], radii, bases, spread, version)

    def base_for(self, albedo: np.ndarray) -> np.ndarray:
        """The Base Color whose Cycles albedo is `albedo` (monotone interpolation of the furnace measurement)."""
        return np.interp(albedo, self.albedo, self.base)

    def radius_for(self, base: np.ndarray, spread: np.ndarray) -> np.ndarray:
        """The Radius (mm) at which Cycles' spread with Base Color `base` is `spread`: bilinear in (base, ln radius)."""
        lr = np.log(self.radii)
        flat_b, flat_s = np.ravel(base).astype(float), np.ravel(spread).astype(float)
        rows = self.base_spread
        res = np.empty(flat_b.shape)
        for c0 in range(0, len(flat_b), 1 << 20):
            b, s = flat_b[c0:c0 + (1 << 20)], flat_s[c0:c0 + (1 << 20)]
            j = np.clip(np.searchsorted(rows, b) - 1, 0, len(rows) - 2)
            f = np.clip((b - rows[j]) / (rows[j + 1] - rows[j]), 0.0, 1.0)[:, None]
            curve = np.maximum.accumulate((1 - f) * self.spread[j] + f * self.spread[j + 1], axis=1)  # spread over ln radius, rising
            k = np.clip((curve < s[:, None]).sum(axis=1), 1, len(lr) - 1)
            lo, hi = np.take_along_axis(curve, (k - 1)[:, None], 1)[:, 0], np.take_along_axis(curve, k[:, None], 1)[:, 0]
            t = np.clip((s - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)
            res[c0:c0 + (1 << 20)] = np.exp(lr[k - 1] + t * (lr[k] - lr[k - 1]))
        return res.reshape(np.shape(base))


def to_cycles(albedo_rgb: np.ndarray, spread_rgb: np.ndarray, table: CyclesTable) -> tuple[np.ndarray, np.ndarray]:
    """Principled BSDF Random Walk (Skin) inputs for a skin of the given diffuse albedo and profile spread (`LUT.spread_rgb`) per channel: Base
    Color (linear) and Radius (mm, with Subsurface Scale 0.001)."""
    base = table.base_for(np.asarray(albedo_rgb, float))
    return base, table.radius_for(base, np.asarray(spread_rgb, float))


# Blender 5.2.3 Cycles, measured on the RTX 4090 (OptiX) by `pipeline/human_render.py: calibrate_cycles`, 1000 px over 24 mm, 1024 samples a pencil;
# Base Color -> albedo under a uniform white world without specular (48 px, 256 samples: the top of the range, 0.8 and above, is noise), and the
# spread of a pencil of light per Base Color (rows) and Radius in mm (columns). Re-measure when Blender's Random Walk (Skin) changes.
CYCLES = CyclesTable(
    base=np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.18, 0.3, 0.45, 0.6, 0.8, 0.95]),
    albedo=np.array([0.0046, 0.0079, 0.0153, 0.0394, 0.0814, 0.1549, 0.2762, 0.4351, 0.6014, 0.9042, 0.9162]),
    radii=np.array([0.75, 1.5, 3.0, 6.0, 12.0]),
    base_spread=np.array([0.01, 0.03, 0.08, 0.18, 0.35, 0.6]),
    spread=np.array([[0.562, 0.803, 1.291, 2.121, 3.041], [0.611, 0.89, 1.459, 2.392, 3.247], [0.672, 1.039, 1.758, 2.812, 3.676],
                     [0.686, 1.085, 1.87, 3.061, 3.893], [0.611, 0.942, 1.609, 2.711, 3.828], [0.544, 0.75, 1.191, 2.004, 3.088]]),
    version="Blender 5.2.3",
)
