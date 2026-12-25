# %% [markdown]
# # NB1 — 背景宇宙
#
# **対応する本文**: 第1章　/　**所要時間**: 3分
#
# **学習目標**
# 1. 各成分の密度がどう薄まり、いつ主役が交代するかを読む
# 2. $\mathcal H(x)$ の3つの漸近則を数値で確認する
# 3. 共形時間 $\eta$ と地平線 $c/\mathcal H$ から、波数ごとの地平線進入時刻を求める

# %%
import numpy as np
import matplotlib.pyplot as plt
from cmbcore import Params, BackgroundCosmology, Recombination
from cmbcore import constants as const
from cmbcore.plotstyle import use_style, save, label, COLORS, INK, MUTED

use_style()
p = Params.fiducial()
bg = BackgroundCosmology(p)
x = np.linspace(-15, 0.7, 800)
a = np.exp(x)
a_eq = p.Omega_r / p.Omega_m
a_L = (p.Omega_m / p.Omega_Lambda)**(1 / 3)
print(f"a_eq = {a_eq:.3e} (z_eq = {1 / a_eq - 1:.0f}),  a_Lambda = {a_L:.3f}")

# %% [markdown]
# ## F1.1 密度の進化
#
# $\rho_r\propto a^{-4},\ \rho_m\propto a^{-3},\ \rho_\Lambda=$ 一定。両対数では直線になり、
# 交点が等密度時刻である。

# %%
fig, (l, r) = plt.subplots(1, 2, figsize=(10, 4.2))
parts = {"radiation": p.Omega_r * a**-4, "matter": p.Omega_m * a**-3,
         r"$\Lambda$": p.Omega_Lambda * np.ones_like(a)}
total = sum(parts.values())
for (name, rho), c in zip(parts.items(), COLORS):
    l.loglog(a, rho, color=c, label=name)
    r.semilogx(a, rho / total, color=c, label=name)
for ax in (l, r):
    for av, s in ((a_eq, r"$a_{\rm eq}$"), (a_L, r"$a_\Lambda$")):
        ax.axvline(av, color=MUTED, lw=0.9)
    ax.set_xlabel("$a$")
l.set_ylabel(r"$\rho_i/\rho_{\rm crit,0}$")
l.set_ylim(1e-2, 1e24)
label(l, a_eq * 1.3, 1e21, r"$a_{\rm eq}$")
label(l, a_L / 1.3, 1e21, r"$a_\Lambda$", ha="right")
r.set_ylabel(r"$\Omega_i(a)$")
l.legend(loc="lower left", bbox_to_anchor=(0, 0.12))
fig.tight_layout()
save("NB1_01_densities")
plt.show()

# %% [markdown]
# ## F1.2 $\mathcal H(x)$ と漸近則
#
# $\mathcal H=aH$ は放射優勢で $e^{-x}$、物質優勢で $e^{-x/2}$、$\Lambda$ 優勢で $e^{x}$。

# %%
fig, ax = plt.subplots()
ax.semilogy(x, bg.Hp(x) / p.H0, color=INK, lw=2.2, label=r"$\mathcal{H}/H_0$")
for amp, s, rng_, lab, c in (
        (np.sqrt(p.Omega_r), -1, (-15, -5.5), r"$\sqrt{\Omega_r}\,e^{-x}$", COLORS[0]),
        (np.sqrt(p.Omega_m), -.5, (-11, 0.7), r"$\sqrt{\Omega_m}\,e^{-x/2}$", COLORS[1]),
        (np.sqrt(p.Omega_Lambda), 1, (-2.5, 0.7), r"$\sqrt{\Omega_\Lambda}\,e^{x}$", COLORS[2])):
    q = np.linspace(*rng_, 50)
    ax.semilogy(q, amp * np.exp(s * q), "--", color=c, lw=1.4, label=lab)
ax.set_xlabel(r"$x=\ln a$")
ax.set_ylabel(r"$\mathcal{H}/H_0$")
ax.legend()
save("NB1_02_hubble")
plt.show()
slope = np.gradient(np.log(bg.Hp(x)), x)
print("dlnH/dx:  x=-14: %.3f   x=-4: %.3f   x=0.6: %.3f"
      % tuple(np.interp([-14, -4, 0.6], x, slope)))

# %% [markdown]
# **読み取り問い** $a_{\rm eq}$ 以前で $\mathcal H$ の傾きが急になるのはなぜか？
#
# <details><summary>答え</summary>
# $H^2\propto\rho$ で、放射は $a^{-4}$、物質は $a^{-3}$。よって $\mathcal H=aH$ は放射優勢で
# $a^{-1}$、物質優勢で $a^{-1/2}$ となる。放射の余分な $a^{-1}$ は波長の赤方偏移による。
# </details>

# %% [markdown]
# ## F1.3 共形時間と地平線進入
#
# 波数 $k$ のモードは $k=\mathcal H/c$、すなわち $c/\mathcal H=1/k$ の瞬間に地平線へ入る。
# 水平線が $1/k$ で、$c/\mathcal H$ との交点が進入時刻である。

# %%
fig, ax = plt.subplots()
m = x <= 0
ax.loglog(a[m], bg.eta(x[m]) / const.Mpc, color=COLORS[0], label=r"$\eta(a)$")
ax.loglog(a[m], const.c / bg.Hp(x[m]) / const.Mpc, color=COLORS[1], label=r"$c/\mathcal{H}$")
xs = np.linspace(-17, 0, 20000)
print("k [H0/c]    a_enter      z_enter")
for n in (10, 100, 1000):
    lam = const.c / (n * p.H0) / const.Mpc
    x_in = xs[np.argmax(bg.Hp(xs) < n * p.H0)]
    ax.axhline(lam, color=MUTED, lw=0.9)
    ax.plot(np.exp(x_in), lam, "o", color=INK, ms=6)
    label(ax, 0.02, lam * 0.62, rf"$1/k,\ k={n}H_0/c$")
    print(f"{n:6d}   {np.exp(x_in):.3e}   {np.exp(-x_in) - 1:9.0f}")
ax.axvline(a_eq, color=MUTED, lw=0.9)
label(ax, a_eq * 1.15, 2e-1, r"$a_{\rm eq}$")
ax.set_xlabel("$a$")
ax.set_ylabel("comoving length [Mpc]")
ax.legend(loc="lower right")
save("NB1_03_horizon")
plt.show()

# %% [markdown]
# ## F1.4 数値表
#
# 検収値: $t_0=13.8\pm0.1$ Gyr、$z_{\rm eq}=3400\pm100$、$\chi(z_*)=13.9\pm0.2$ Gpc。

# %%
rec = Recombination(bg, p)
chi = float(bg.comoving_distance(rec.x_star())) / const.Gpc
table = [("t_0 [Gyr]", bg.t0 / const.Gyr, 13.8, 0.1), ("z_eq", bg.z_eq(), 3400, 100),
         ("chi(z_*) [Gpc]", chi, 13.9, 0.2), ("eta_0 [Mpc]", bg.eta0 / const.Mpc, None, None)]
for name, val, target, tol in table:
    ok = "" if target is None else f"  target {target} +- {tol}: {'OK' if abs(val - target) < tol else 'NG'}"
    print(f"{name:16s} {val:10.4g}{ok}")

# %% [markdown]
# **読み取り問い** $\Omega_\Lambda=0$（物質で平坦を保つ）にすると $\eta_0$ は大きくなるか？
#
# <details><summary>答え</summary>
# 小さくなる。同じ $H_0$ で比べると、物質だけの宇宙は過去の $H$ がより大きく、
# $\eta_0=\int c\,dx/\mathcal H$ の被積分関数が小さい。下のセルで確かめられる。
# </details>

# %%
flat = Params(Omega_c=1 - p.Omega_b - p.Omega_r)
print(f"eta_0: fiducial {bg.eta0 / const.Mpc:.0f} Mpc -> "
      f"Omega_Lambda=0: {BackgroundCosmology(flat).eta0 / const.Mpc:.0f} Mpc")

# %% [markdown]
# ## 【課題】
# 1. $k=3000H_0/c$ のモードは等密度の前に入るか後に入るか。図から予想し、数値で確かめよ。
# 2. $h$ を 0.60 と 0.75 に変えて（$\Omega_ih^2$ 固定、`Params.physical(h=...)`）$t_0$ を比べよ。
# 3. 物質優勢で $\eta\propto a^{1/2}$ を、`np.gradient` で傾きを出して確認せよ。
#
# **本文との対応**: 演習 1-1〜1-3。
