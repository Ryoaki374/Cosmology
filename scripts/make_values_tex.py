#!/usr/bin/env python3
"""Generate ``textbook/values.tex`` from ``figures/values.json``.

The prose cites every computed number as ``\\val{key}`` (the number) or
``\\pct{key}`` (the number times 100, for relative changes; add ``\\%``). Keys
are those of ``values.json`` with ``_``, ``.`` and ``+`` replaced by ``-``.
An unknown key stops the LaTeX run.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Decimals of ``\val`` (default: 3 significant digits, integers as they are).
DECIMALS = {
    "z_eq": 0, "z_star": 0, "class_z_star": 1, "chi_star_Mpc": 0, "eta0_Mpc": 0,
    "chi_star_Gpc": 2, "r_s_star_Mpc": 1, "class_r_s_Mpc": 1, "theta_star_100": 3,
    "class_theta_star_100": 3, "theta_star_deg": 2, "l_acoustic": 0, "l_D": 0,
    "l_horizon": 0, "age_Gyr": 2, "eta_star_Mpc": 0, "t_star_kyr": 0,
    "k_D_star_invMpc": 3, "k_D_early_invMpc": 3, "l1_predicted": 1, "l2_predicted": 1,
    "l3_predicted": 1, "early_z_star": 0, "late_z_star": 0, "early_l_A": 0,
    "late_l_A": 0, "Omega_Lambda": 4, "Omega_m": 4, "Omega_b": 4, "z_Xe_half": 0,
    "z_Xe_tenth": 0, "z_visibility_peak": 0, "FWHM_z": 0, "delta_z_visibility": 0,
    "class_l2_over_l1": 3, "l2_over_l1": 3, "sw_plateau_uK2": 0, "D10_sw": 0,
    "D10_total": 0, "D2_isw_late": 0, "Omega_b_h2": 4, "Omega_c_h2": 3, "T_CMB_K": 4,
    "early_r_s_Mpc": 1, "late_r_s_Mpc": 1, "early_sigma_z": 0, "late_sigma_z": 0,
    "z_re_for_tau_0.054": 2, "T_star_K": 0, "kT_star_eV": 3, "l_pivot": 0,
    "l_D_power": 0, "R_over_Psi": 2, "R_over_Psi_sq": 2, "ex_noL_age_Gyr": 2,
    "ex_noL_eta0_Mpc": 0, "ex_rms_uK": 0, "ex_l1_a0p5": 0, "ex_doran_worst": 0, "bump_coherence_z15": 1, "rs_start_Mpc": 1,
    "ex_degeneracy_l1": 1, "ex_degeneracy_lA": 1, "sigma_eta_Mpc": 0,
    **{f"src_phase_{m}": 2 for m in (1, 2, 3)}, **{f"phi_{m}": 3 for m in (1, 2, 3)},
    **{f"{c}Dl_peak{m}_uK2": 0 for c in ("", "class_") for m in (1, 2, 3)},
}
DECIMALS.update({f"mnu_{m}_theta_h": 3 for m in ("0.06", "0.12", "0.3", "0.6")})


def number(v: float, decimals: int | None) -> str:
    """LaTeX text of ``v`` that works inside and outside math mode."""
    if isinstance(v, int):
        return str(v)
    if decimals is not None:
        s = f"{v:.{decimals}f}"
    elif v != 0 and not 1e-3 <= abs(v) < 1e5:
        mantissa, power = f"{v:.2e}".split("e")
        s = rf"{mantissa}\times10^{{{int(power)}}}"
    else:
        s = f"{v:#.3g}".rstrip(".")
    return rf"\ensuremath{{{s}}}"


def percent(v: float) -> str:
    p = 100.0 * v
    digits = 1 if abs(p) >= 0.095 or p == 0 else 1 - math.floor(math.log10(abs(p)))
    return rf"\ensuremath{{{p:.{digits}f}}}"


def tex_key(key: str) -> str:
    return re.sub(r"[_.+]", "-", key)


def main() -> None:
    values = json.loads((ROOT / "figures" / "values.json").read_text())
    lines = ["% AUTO-GENERATED from figures/values.json by scripts/make_values_tex.py.",
             r"\newcommand{\cmbvalue}[2]{\ifcsname #1@#2\endcsname\csname #1@#2\endcsname"
             r"\else\errmessage{Unknown value key: #2}\fi}",
             r"\newcommand{\val}[1]{\cmbvalue{val}{#1}}",
             r"\newcommand{\pct}[1]{\cmbvalue{pct}{#1}}"]
    seen = set()
    for key, v in values.items():
        k = tex_key(key)
        if k in seen:
            raise SystemExit(f"key collision after renaming: {key}")
        seen.add(k)
        lines.append(rf"\expandafter\def\csname val@{k}\endcsname{{{number(v, DECIMALS.get(key, 3 if key.startswith('dln_') else None))}}}")
        if isinstance(v, float) and abs(v) < 2:
            lines.append(rf"\expandafter\def\csname pct@{k}\endcsname{{{percent(v)}}}")
    out = ROOT / "textbook" / "values.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(values)} values)")


if __name__ == "__main__":
    main()
