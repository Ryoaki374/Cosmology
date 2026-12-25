# %% [markdown]
# # NB4 — 視線積分と伝達関数
#
# **対応する本文**: 第10章　/　**所要時間**: 3分
#
# **学習目標**
# 1. ソース関数 $\tilde S(k,x)$ が「いつ・どこから」光を出しているかを成分ごとに見る
# 2. $\tilde S$ と $j_\ell$ の積がなぜ激しく打ち消し合うかを確かめる
# 3. 伝達関数 $\Theta_\ell(k)$ と、低 $k$ での Sachs–Wolfe 極限を数値で検証する

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn
from cmbcore import Params, PowerSpectrum
from cmbcore import constants as const
from cmbcore.spectrum import k_grid, SOURCE_TERMS
from cmbcore.plotstyle import (use_style, save, label, ramp, COLORS, SOURCE_COLORS,
                               INK, MUTED)

use_style()
p = Params.fiducial()
ps = PowerSpectrum(p)
bg, rec = ps.bg, ps.rec
x_star = rec.x_star()
chi_star = float(bg.comoving_distance(x_star)) / const.Mpc
print(f"x_* = {x_star:.3f},  chi_* = {chi_star:.0f} Mpc")
NAMES = {"sw": r"$\tilde g\,(\Theta_0+\Psi+\Pi/4)$", "doppler": "Doppler",
         "isw": "ISW", "pol": r"$\Pi$ derivatives"}

# %% [markdown]
# ## F4.1 ソース関数の4成分
#
# $$\tilde S=\tilde g\Big[\Theta_0+\Psi+\tfrac14\Pi\Big]+e^{-\tau}(\Psi'-\Phi')
# -\tfrac{1}{ck}(\mathcal H\tilde g v_b)'+\tfrac{3}{4c^2k^2}\big[\mathcal H(\mathcal H\tilde g\Pi)'\big]'$$
#
# 左列は再結合の前後、右列は今日まで。

# %%
ks_show = np.array([0.01, 0.06]) / const.Mpc
x_fine = np.linspace(-8, 0, 6000)
_, _, S2 = ps.source_terms(ks_show, x_los=x_fine)
fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharey="col",
                         gridspec_kw={"width_ratios": [1.5, 1]})
for row, k, S in zip(axes, (0.01, 0.06), S2):
    for name, s in zip(SOURCE_TERMS, S):
        for ax in row:
            ax.plot(x_fine, s, color=SOURCE_COLORS[name], label=NAMES[name], lw=1.5)
    row[0].set_xlim(-7.4, -6.4)
    row[1].set_xlim(-6.4, 0)
    row[1].set_ylim(-0.12, 0.12)
    row[0].set_ylabel(r"$\tilde S(k,x)$")
    row[0].set_title(rf"$k={k}\ \mathrm{{Mpc}}^{{-1}}$: recombination", loc="left")
    row[1].set_title("after recombination", loc="left")
for ax in axes[1]:
    ax.set_xlabel(r"$x=\ln a$")
axes[0, 0].legend(loc="lower left", fontsize=9)
fig.tight_layout()
save("NB4_01_source_terms")
plt.show()

# %% [markdown]
# **何を読み取るか** 主役は幅の狭い $\tilde g$ とその微分に比例する項で、光のほとんどは $x_*$ の薄い殻から
# 来る。Doppler 項は山が高く見えるが、正負が隣り合うので積分するとほとんど消える。
# ISW 項だけは再結合の直後（放射の名残り）と今日の近く（$\Lambda$ 期）に尾を引き、
# $k$ が大きいほど小さい。
#
# **読み取り問い** Doppler 項の符号が $x_*$ の前後で入れ替わるのはなぜか？
#
# <details><summary>答え</summary>
# $(\mathcal H\tilde g v_b)'$ は、ほぼ一定の速度 $v_b$ に $\tilde g'$ を掛けたものだから、$\tilde g$ の山の
# 前後で符号が変わる。したがって $j_\ell$ がその幅で一定なら打ち消し合い、$j_\ell$ の傾きだけが残る。
# 部分積分前の $j_\ell'$ の形に戻るのと同じことである。
# </details>

# %% [markdown]
# ## F4.4 カーネル $j_\ell(k\chi_*)$
#
# $j_\ell(z)$ は $z<\ell$ でほぼゼロ、$z\simeq\ell+1/2$ で最初の山を作り、その後 $1/z$ で減衰しながら
# 振動する。これが対応 $\ell\simeq k\chi_*$ を与える。

# %%
fig, ax = plt.subplots()
kk = np.linspace(1e-5, 0.1, 6000)
for l, c in zip((20, 220, 500, 1000), ramp(4)):
    ax.plot(kk, l * spherical_jn(l, kk * chi_star), color=c, lw=1.0, label=rf"$\ell={l}$")
    ax.plot((l + 0.5) / chi_star, -2.6, "^", color=c, ms=7, clip_on=False)
ax.set_xlim(0, 0.1)
ax.set_ylim(-2.6, 4)
ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$   (triangles: $k=(\ell+1/2)/\chi_*$)")
ax.set_ylabel(r"$\ell\,j_\ell(k\chi_*)$")
ax.legend(loc="upper center", ncol=4)
save("NB4_02_bessel")
plt.show()

# %% [markdown]
# ## F4.3 被積分関数の打ち消し合い
#
# $\ell=220$ について、寄与が最大になる波数付近（左）とその約10倍の波数（右）で
# $\tilde S\,j_\ell$ と累積積分を描く。

# %%
l = 220
xx = np.linspace(-8, 0, 16000)
k_pair = (0.0185, 0.2)
_, _, S1 = ps.source_terms(np.array(k_pair) / const.Mpc, x_los=xx)
fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.4), sharex="col")
for col, k, S in zip(axes.T, k_pair, S1.sum(axis=1)):
    z = k / const.Mpc * bg.comoving_distance(xx)
    f = S * spherical_jn(l, np.clip(z, 1e-12, None))
    cum = np.concatenate(([0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(xx))))
    col[0].plot(xx, f / np.abs(S).max(), color=COLORS[0], lw=1.1)
    col[1].plot(xx, cum / np.abs(S).max(), color=INK, lw=1.3)
    col[0].set_title(rf"$\ell={l},\ k={k}\ \mathrm{{Mpc}}^{{-1}}$", loc="left")
    col[1].set_xlim(-7.3, -6.3)
    col[1].set_xlabel(r"$x$")
    for ax in col:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    print(f"k={k}: |正味の積分| / 絶対値の積分 = {abs(cum[-1]) / np.trapezoid(np.abs(f), xx):.2f}")
axes[0, 0].set_ylabel(r"$\tilde S\,j_\ell\ /\ \max|\tilde S|$")
axes[1, 0].set_ylabel(r"$\int^{x}\tilde S\,j_\ell\,dx'\ /\ \max|\tilde S|$")
fig.tight_layout()
save("NB4_03_integrand")
plt.show()

# %% [markdown]
# **何を読み取るか** $k\chi_*\simeq\ell$ では $j_\ell$ が殻の中でほとんど変わらず、積分はほぼそのまま残る。
# $k$ が大きくなると $j_\ell$ が殻の厚みの中で振動し、正と負が消し合う。$x$ の刻みが粗いと、
# 消えるはずの部分が誤差として残る。`cmbcore` は再結合の殻に点を集め（$\Delta x\simeq2\times10^{-3}$）、
# $j_\ell$ の表は1周期を20点で刻む。

# %% [markdown]
# ## F4.2 伝達関数 $\Theta_\ell(k)$

# %%
ells = np.array([2, 100, 220, 500, 1000])
ks, xl, Stot = ps.sources(k_grid(nk=120) / const.Mpc)
kf, Th = ps.los_integral(ells, ks, xl, Stot)
km = kf * const.Mpc
fig, axes = plt.subplots(len(ells), 1, figsize=(7, 8.4))
for ax, l, T in zip(axes, ells, Th):
    c = max((l + 0.5) / chi_star, 1e-4)
    m = km < (6 * c if l > 2 else 3e-3)
    ax.plot(km[m], T[m], color=COLORS[0], lw=1.0)
    ax.axvline(c, color=MUTED, lw=0.8)
    ax.set_xlim(0, km[m].max())
    ax.set_ylabel(rf"$\Theta_{{{l}}}(k)$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
axes[-1].set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$   (vertical line: $k=(\ell+1/2)/\chi_*$)")
fig.align_ylabels(axes)
fig.tight_layout()
save("NB4_04_theta_l")
plt.show()

# 検収: 刻み起因のギザつきがない = 1点おきの値から残りの点をスプラインで再現できる
for l, T in zip(ells, Th):
    guess = CubicSpline(kf[::2], T[::2])(kf[1:-1:2])
    jag = np.abs(guess - T[1:-1:2]).max() / np.abs(T).max()
    print(f"l={l:5d}: 1点おきの補間との差 / 最大値 = {jag:.1e}")
    assert jag < 0.02

# %% [markdown]
# **何を読み取るか** $k=(\ell+1/2)/\chi_*$ より小さい $k$ ではゼロ、そこで急に立ち上がり、
# 大きい $k$ では振動しながら減る。同じ $\ell$ に大きい $k$ も混ざるのは、波面を斜めに見た方向が
# 長い波長に見えるからである（本文 10.5）。

# %% [markdown]
# ## $C_\ell$ への寄与: どの $k$ が効くか

# %%
fig, ax = plt.subplots()
for l, T, c in zip(ells[1:], Th[1:], ramp(4)):
    y = ps.P_R(kf) * T ** 2
    ax.semilogx(km, y / y.max(), color=c, lw=0.9, label=rf"$\ell={l}$")
ax.set_xlim(3e-3, 0.3)
ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
ax.set_ylabel(r"$\mathcal{P}_\mathcal{R}(k)\,\Theta_\ell^2(k)$  (max = 1)")
ax.legend(loc="upper right")
save("NB4_05_cl_integrand")
plt.show()

# %% [markdown]
# ## 検収: Sachs–Wolfe 極限
#
# 本文 10.6 の式 $\Theta_\ell\to\frac13\Psi(x_*)j_\ell(k\chi_*)$ は「物質優勢で、ポテンシャルが一定」という
# 理想化の下の結果である。まずその条件が満たされる宇宙（放射をほぼ消し、$\Lambda=0$）で式そのものを確かめ、
# 次に現実の宇宙でどれだけずれるかを見る。

# %%
def sw_terms(params, kchi, l=2):
    """Theta_l の各項を SW 近似 Psi(x_*)/3 * j_l(k chi_*) で割ったもの。"""
    q = PowerSpectrum(params)
    xs = q.rec.x_star()
    chi = float(q.bg.comoving_distance(xs))
    k = kchi / chi
    ref = float(q.solver.solve(k)["Psi"](xs)) / 3 * spherical_jn(l, kchi)
    _, xl, S = q.source_terms([k], nproc=1)
    j = spherical_jn(l, np.clip(k * q.bg.comoving_distance(xl), 1e-12, None))
    return simpson(S[0] * j, x=xl) / ref


matter = Params(h=0.674, Omega_b=0.05, Omega_c=0.95 - 2e-5, T_CMB=2.7255 / 8, N_eff=0.0)
print("Theta_2 / [Psi(x_*)/3 * j_2(k chi_*)]")
print("宇宙          k chi_*   合計    SW     Doppler   ISW")
for name, q in (("matter only", matter), ("fiducial   ", p)):
    for kchi in (0.5, 1.0, 2.0):
        r = sw_terms(q, kchi)
        print(f"{name}   {kchi:4.1f}   {r.sum():6.3f}  {r[0]:6.3f}  {r[1]:+6.3f}   {r[2]:+6.3f}")
        assert abs(r.sum() - 1) < 0.05

# %% [markdown]
# **何を読み取るか** 物質だけの宇宙では $\Theta_0+\Psi=\Psi/3$ が 0.1% で成り立ち、残りの 2% は Doppler 項である。
# 現実の宇宙では $z_*$ で放射がまだ 25% ほど残っているため $\Theta_0+\Psi$ は $\Psi/3$ より 2 割大きい。
# 一方で、放射が薄まる間に $\Psi$ が浅くなる早期 ISW が逆向きに 2 割効き、合計は低 $k$ で $\Psi(x_*)/3$ に
# ほぼ戻る。合計が合っていても、中身は「$\Theta_0+\Psi=\Psi/3$」ではない点に注意する。

# %% [markdown]
# ## 【課題】
# 1. `x_los` の点を 400 に減らして $\Theta_{1000}(k)$ を計算し、どこから崩れるか調べよ。
# 2. ソースから Doppler 項を除いて $\Theta_{220}(k)$ を描き、全体と比べよ。
# 3. $\ell=2$ で大きい $k$ の寄与が残るのはどの項のせいか、項ごとの $\Theta_2(k)$ で確かめよ。
#
# **本文との対応**: 演習 10-1, 10-3, 10-4。
