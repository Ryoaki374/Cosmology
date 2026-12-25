# %% [markdown]
# # NB0 — 環境・単位系・熱史の下ごしらえ
#
# **対応する本文**: 序章・第2章　/　**所要時間**: 5分
#
# **学習目標**
# 1. `cmbcore` が動くことを確認し、SI 定数と天文単位の換算に慣れる
# 2. $\Omega_{\gamma0}h^2$ と $\Omega_{\nu0}h^2$ を定数だけから計算する（本文 S2.2）
# 3. 黒体スペクトル・$g_*(T)$・反応率 $\Gamma/H$ から「CMB がいつ自由になったか」を読む

# %%
import numpy as np
import matplotlib.pyplot as plt
from cmbcore import Params, BackgroundCosmology, Recombination
from cmbcore import constants as const
from cmbcore.io import ROOT
from cmbcore.plotstyle import use_style, save, label, COLORS, INK, MUTED

use_style()
rng = np.random.default_rng(5220)   # 乱数を使うセルは全てこの種から

# %% [markdown]
# ## 1. 定数と単位
#
# 本書は SI 単位で $c$ を明示する。各定数の出典は `cmbcore/constants.py` のコメントにある
# （CODATA 2018 / IAU）。

# %%
for name, unit in (("c", "m/s"), ("G", "m^3/kg/s^2"), ("hbar", "J s"),
                   ("k_B", "J/K"), ("m_e", "kg"), ("m_H", "kg"),
                   ("sigma_T", "m^2"), ("Mpc", "m"), ("eV", "J")):
    print(f"{name:8s} = {getattr(const, name):.6e} {unit}")

# %% [markdown]
# ## 2. 光子とニュートリノの密度パラメータ
#
# 黒体のエネルギー密度は $\rho_\gamma c^2 = a_{\rm rad}T^4$。臨界密度
# $\rho_{\rm crit}=3H_0^2/8\pi G$ で割ると $h$ は $h^2$ の形でしか残らないので、
# $\Omega_{\gamma0}h^2$ は $T_{\rm CMB}$ だけで決まる。

# %%
p = Params.fiducial()
H100 = 1e5 / const.Mpc                                  # 100 km/s/Mpc
rho_crit_h2 = 3 * H100**2 / (8 * np.pi * const.G)
omega_gamma = const.a_rad * p.T_CMB**4 / const.c**2 / rho_crit_h2
omega_nu = p.N_eff * 7 / 8 * (4 / 11)**(4 / 3) * omega_gamma
print(f"Omega_gamma h^2 = {omega_gamma:.4e}   (Params: {p.Omega_gamma * p.h**2:.4e})")
print(f"Omega_nu    h^2 = {omega_nu:.4e}   (Params: {p.Omega_nu * p.h**2:.4e})")
assert abs(omega_gamma - 2.47e-5) < 1e-7

# %% [markdown]
# **読み取り問い** `Params(h=0.70)` にすると $\Omega_{\gamma0}h^2$ は変わるか？
#
# <details><summary>答え</summary>
# 変わらない。$\rho_\gamma$ は $T_{\rm CMB}$ だけで決まり、$h$ は割り算の
# $\rho_{\rm crit}\propto h^2$ にしか入らない。変わるのは $\Omega_{\gamma0}$ のほうである。
# </details>

# %% [markdown]
# ## 3. 黒体スペクトル（本文 図2.2）
#
# COBE/FIRAS の測定値（Fixsen et al. 1996; NASA LAMBDA）を、$T=2.7255$ K のプランク関数と
# 重ねる。上段の誤差棒は線より細くて見えないので、下段に残差を示す。

# %%
nu, I_obs, res, err, _ = np.loadtxt(ROOT / "notebooks/data/firas_monopole.csv",
                                    delimiter=",").T            # cm^-1, MJy/sr, kJy/sr


def planck(nu_cm, T):
    """プランク関数 B_nu(T) [MJy/sr]。"""
    f = nu_cm * 100 * const.c
    h = 2 * np.pi * const.hbar
    return 2 * h * f**3 / const.c**2 / np.expm1(h * f / (const.k_B * T)) * 1e20


fig, (a, b) = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True,
                           gridspec_kw={"height_ratios": [2.4, 1]})
x = np.linspace(0.5, 22, 400)
a.plot(x, planck(x, 2.725), label="Planck function, $T=2.725$ K")
a.plot(nu, I_obs, "o", ms=4, color=INK, label="COBE/FIRAS")
a.set_ylabel(r"$I_\nu$ [MJy sr$^{-1}$]")
a.legend()
b.errorbar(nu, res, err, fmt="o", ms=3.5, lw=1, color=INK)
b.axhline(0, color=COLORS[0], lw=1.2)
b.set_xlabel(r"frequency [cm$^{-1}$]")
b.set_ylabel("residual\n" + r"[kJy sr$^{-1}$]")
save("NB0_01_blackbody")
plt.show()
rms = np.sqrt(np.sum((res / err)**2) / np.sum(err**-2.0))        # 重み付き rms [kJy/sr]
print("重み付き rms 残差 / ピーク強度 = %.1e" % (rms * 1e-3 / I_obs.max()))

# %% [markdown]
# **読み取り問い** 残差はピーク強度の何分の1か。なぜ「CMB は熱平衡だった」証拠になるのか？
#
# <details><summary>答え</summary>
# 重み付き rms で約 $5\times10^{-5}$（上の出力）。黒体形は、光子数を変える反応（二重コンプトン・制動放射）が膨張より
# 十分速かった時代（$z\gtrsim2\times10^6$）に作られ、その後の自由膨張は黒体形を保ったまま
# 温度だけを $1/a$ で下げる。
# </details>

# %% [markdown]
# ## 4. 有効自由度 $g_*(T)$（本文 図2.1）
#
# 理想気体の各粒子 $i$（自由度 $g_i$, 質量 $m_i$）について
# $$\frac{\rho_i}{\frac{\pi^2}{30}T^4}=g_i\frac{15}{\pi^4}\int_0^\infty
# \frac{u^2\sqrt{u^2+(m_i/T)^2}}{e^{\sqrt{u^2+(m_i/T)^2}}\pm1}du$$
# を足し上げる。QCD 転移は $T=150$ MeV での階段として扱う（実際は滑らかなクロスオーバー）。
# $e^\pm$ 消滅後のニュートリノ温度は $T_\nu=(4/11)^{1/3}T_\gamma$ とする。

# %%
u = np.linspace(1e-4, 40, 3000)


def rho_ratio(m, T, sign):
    """1自由度あたりの rho/(pi^2 T^4/30)。sign=-1: ボソン, +1: フェルミオン。"""
    e = np.sqrt(u[:, None]**2 + (m / T)**2)
    f = u[:, None]**2 * e / (np.exp(np.minimum(e, 500)) + sign)
    return 15 / np.pi**4 * np.trapezoid(f, u, axis=0)


GeV = 1e3   # 質量は MeV 単位
quarks = [(12, 2.2), (12, 4.7), (12, 95), (12, 1.27 * GeV), (12, 4.18 * GeV), (12, 173 * GeV)]
leptons = [(4, 0.511), (4, 105.7), (4, 1776.9)]
bosons = [(6, 80.4 * GeV), (3, 91.2 * GeV), (1, 125 * GeV)]
T = np.geomspace(1e-2, 1e6, 700)
g = 2 * np.ones_like(T)
for gi, m in leptons:
    g += gi * rho_ratio(m, T, 1)
for gi, m in bosons:
    g += gi * rho_ratio(m, T, -1)
g += np.where(T > 150, 16 + sum(gi * rho_ratio(m, T, 1) for gi, m in quarks),
              3 * rho_ratio(138, T, -1))
s_e = rho_ratio(0.511, T, 1) / (7 / 8)               # 0..1: 残っている e+- の割合
g += 7 / 8 * 6 * ((4 + 7 * s_e) / 11)**(4 / 3)

fig, ax = plt.subplots()
ax.semilogx(T, g)
ax.set_yscale("log")
ax.invert_xaxis()
ax.set_yticks([3.36, 10.75, 61.75, 106.75], ["3.36", "10.75", "61.75", "106.75"])
ax.minorticks_off()
ax.set_xlabel(r"$T$ [MeV]")
ax.set_ylabel(r"$g_*(T)$")
for Tx, yy, s in ((8e5, 72, "all Standard Model\nparticles"), (110, 28, "QCD transition"),
                  (0.06, 6.6, r"$e^\pm$ annihilation")):
    label(ax, Tx, yy, s)
save("NB0_02_gstar")
plt.show()
print(f"g*(T=1 TeV) = {g[-1]:.2f}, g*(10 keV) = {g[0]:.2f}")

# %% [markdown]
# ## 5. 反応率と膨張率（本文 図2.3）
#
# $\Gamma/H>1$ の間、その反応は平衡を保つ。弱い相互作用は $\Gamma\sim G_F^2T^5$、
# 光子から見たトムソン散乱は $\Gamma_T=n_e\sigma_Tc$（$X_e$ は `Recombination`）。

# %%
bg = BackgroundCosmology(p)
rec = Recombination(bg, p)
xx = np.linspace(-11.8, 0, 1500)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=False)
Tn = np.geomspace(0.05, 20, 300)                                 # MeV
g_int = np.interp(Tn, T, g)
MPL, GF = 1.2209e22, 1.1664e-11                                  # MeV, MeV^-2
axes[0].loglog(Tn, GF**2 * Tn**5 / (1.66 * np.sqrt(g_int) * Tn**2 / MPL))
axes[0].invert_xaxis()
axes[0].set_xlabel(r"$T$ [MeV]")
axes[0].set_ylabel(r"$\Gamma/H$")
axes[0].set_title(r"weak interaction, $\Gamma\simeq G_F^2T^5$")
ratio = np.abs(rec.dtau(xx))
axes[1].loglog(np.exp(xx), ratio, color=COLORS[1])
axes[1].axvline(np.exp(rec.x_star()), color=MUTED, lw=1)
label(axes[1], np.exp(rec.x_star()) * 1.2, 1e3, r"$\tau=1$")
axes[1].set_xlabel("$a$")
axes[1].set_title(r"Thomson scattering, $\Gamma_T=n_e\sigma_Tc$")
for ax in axes:
    ax.axhline(1, color=INK, lw=0.9)
fig.tight_layout()
save("NB0_03_rates")
plt.show()
Tdec = np.interp(1, (GF**2 * Tn**3 * MPL / 1.66 / np.sqrt(g_int)), Tn)
print(f"弱い相互作用の脱結合: T ~ {Tdec:.1f} MeV")
print(f"トムソン散乱: Gamma/H = 1 となる z = {np.exp(-np.interp(-1, -ratio, xx)) - 1:.0f}")

# %% [markdown]
# **読み取り問い** トムソン散乱の $\Gamma/H$ が $a\simeq10^{-3}$ で急落するのはなぜか？
#
# <details><summary>答え</summary>
# 膨張による希釈（$\propto a^{-3}/H$）だけなら緩やかなべきで減る。急落は電子が水素に
# 捕まって $n_e$ そのものが $\sim10^{-4}$ 倍に減るためで、これが再結合（第3章）である。
# </details>
#
# ## 【課題】
# 1. `Params.callin2006()` の密度パラメータを表示し、fiducial と比べよ。
# 2. $T_{\rm CMB}=3$ K にすると $z_{\rm eq}$ はいくつになるか。`Params(T_CMB=3.0)` で確かめよ。
# 3. $g_*$ の図で QCD 転移の温度を 200 MeV に変え、どの範囲が変わるか述べよ。
#
# **本文との対応**: 演習 2-1, 2-2（$\Omega_{\gamma0}h^2$ と $T_\nu/T_\gamma$）。
