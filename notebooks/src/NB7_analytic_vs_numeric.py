# %% [markdown]
# # NB7 — 解析解と数値解の突き合わせ
#
# **対応する本文**: 第8〜9章、第12章　/　**所要時間**: 1分
#
# **学習目標**
# 1. WKB 解がどこまで正しいか、何を入れ忘れると外れるかを数値で確かめる
# 2. 放射優勢期のポテンシャルの減衰と、ニュートリノの影響を見る
# 3. 拡散減衰の式 $e^{-k^2/k_D^2}$ が使える範囲を知る
# 4. ピークの位置を $\ell_A$ と位相のずれから予言する
#
# 解析式は、教育目的でこのノートブックに直接書く。

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.special import gamma
from cmbcore import Params, BackgroundCosmology, Recombination, PerturbationSolver, analytic
from cmbcore import constants as const
from cmbcore.io import read_spectrum
from cmbcore.plotstyle import use_style, save, label, ramp, COLORS, INK, MUTED

use_style()


def setup(p):
    bg = BackgroundCosmology(p)
    rec = Recombination(bg, p)
    return bg, rec, PerturbationSolver(bg, rec, p)


p = Params.fiducial()
bg, rec, solver = setup(p)
xs = rec.x_star()
Mpc = const.Mpc

# %% [markdown]
# ## F7.1 WKB 解と数値解
#
# $Y=\Theta_0+\Phi$ とおくと、強結合の極限で（本文 8.2–8.4）
#
# $$\ddot Y+\frac{\dot R_s}{1+R_s}\dot Y+k^2c_s^2Y=k^2c_s^2\big[\Phi-(1+R_s)\Psi\big]$$
#
# 右辺を Green 関数で積分した WKB 解は
#
# $$Y=(1+R_s)^{-1/4}\left\{Y_i\cos kr_s+\frac{k}{\sqrt3}\int_0^\eta
# (1+R_s')^{-1/4}\big[\Phi-(1+R_s')\Psi\big]\sin(kr_s-kr_s')\,d\eta'\right\}$$

# %%
def wkb(res, x_eval):
    """駆動積分つき WKB 解 Theta_0。Phi, Psi は数値解のものを使う。"""
    x = np.linspace(-17.5, float(np.max(x_eval)), 60000)
    k = res.k
    eta, Rs, phase = bg.eta(x), rec._Rs(x), k * rec.r_s(x)
    F = (1 + Rs) ** -0.25 * (res["Phi"](x) - (1 + Rs) * res["Psi"](x)) * k / np.sqrt(3)

    def cumulative(f):
        return np.concatenate(([0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(eta))))

    C, S = cumulative(F * np.cos(phase)), cumulative(F * np.sin(phase))
    Yi = float(res["Theta0"](x[0]) + res["Phi"](x[0]))
    home = Yi * np.cos(phase)
    Y = (1 + Rs) ** -0.25 * (home + np.sin(phase) * C - np.cos(phase) * S)
    bare = (1 + Rs) ** -0.25 * home
    return (np.interp(x_eval, x, Y - res["Phi"](x)),
            np.interp(x_eval, x, bare - res["Phi"](x)))


x = np.linspace(-12, xs + 0.25, 3000)
fig, axes = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True)
print("k [1/Mpc]   WKB と理想流体の数値解の差 / 振幅    WKB と全方程式の差 / 振幅   （x < x_* - 0.3）")
for ax, km in zip(axes, (0.03, 0.1)):
    res = solver.solve(km / Mpc)
    full = res["Theta0"](x)
    ideal = analytic.ideal_fluid_mode(solver, res, x)[0]
    W, bare = wkb(res, x)
    ax.plot(x, full, color=INK, lw=2, label="full numerical")
    ax.plot(x, W, color=COLORS[0], ls="--", label="WKB with driving")
    ax.plot(x, bare, color=COLORS[1], ls=":", label="WKB without driving")
    ax.axvline(xs, color=MUTED, lw=0.9)
    ax.set_ylabel(r"$\Theta_0$")
    ax.set_title(rf"$k={km}\ \mathrm{{Mpc}}^{{-1}}$", loc="left")
    m = x < xs - 0.3
    amp = np.abs(ideal[m]).max()
    e1, e2 = np.abs(W - ideal)[m].max() / amp, np.abs(W - full)[m].max() / amp
    print(f"{km:6.2f}            {e1:.3f}                              {e2:.3f}")
    assert e1 < 0.03
axes[0].legend(loc="lower left")
axes[-1].set_xlabel(r"$x=\ln a$   (vertical line: $x_*$)")
fig.tight_layout()
save("NB7_01_wkb")
plt.show()

# %% [markdown]
# **何を読み取るか** 駆動の積分を入れた WKB 解は数値解にほぼ重なる。駆動を落とすと振幅も位相も合わない。
# 振幅は、地平線に入った直後にポテンシャルが減衰することで大きくなる。$k=0.1$ で $x_*$ に近づくと
# WKB のほうが大きくなるのは、WKB が拡散減衰を含まないためである。

# %% [markdown]
# ## F7.2 放射優勢期のポテンシャル
#
# 異方性応力がない放射優勢の宇宙では $\Phi=3\Phi_i\,\dfrac{\sin y-y\cos y}{y^3},\ y=k\eta/\sqrt3$（本文 8.4）。

# %%
no_nu = Params(N_eff=0.0)
b0, r0, s0 = setup(no_nu)
km = 2.0
y = np.linspace(0.02, 14, 1500)
fig, ax = plt.subplots()
ana = 3 * (np.sin(y) - y * np.cos(y)) / y ** 3
ax.plot(y, ana, color=INK, lw=2, label="analytic")
for b, s, c, ls, text in ((b0, s0, COLORS[1], "--", "numerical, no neutrinos"),
                          (bg, solver, COLORS[0], "-.", r"numerical, $N_{\rm eff}=3.046$")):
    r = s.solve(km / Mpc)
    grid = np.linspace(-17.5, -8, 20000)
    yy = km / Mpc * b.eta(grid) / np.sqrt(3)
    Phi = np.interp(y, yy, r["Phi"](grid)) / float(r["Phi"](-17.5))
    ax.plot(y, Phi, color=c, ls=ls, lw=1.5, label=text)
    print(f"{text:36s} 解析解との差の最大 = {np.abs(Phi - ana).max():.3f}")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel(r"$y=k\eta/\sqrt{3}$")
ax.set_ylabel(r"$\Phi/\Phi_i$")
ax.legend()
save("NB7_02_radiation_potential")
plt.show()

# %% [markdown]
# **何を読み取るか** ニュートリノがなければ解析解に一致する。残る差は、わずかに存在する物質による。
# ニュートリノがあると、自由に流れて異方性応力を作るぶん、減衰の進み方が少し変わる。

# %% [markdown]
# ## F7.3 拡散減衰の包絡線
#
# 振動の振幅 $\mathcal A^2=[\Theta_0+(1+R_s)\Psi]^2+3(1+R_s)\Theta_1^2$ を、全方程式と
# 理想流体（拡散なし）で比べる。比が減衰因子で、本文 9.4 の予言は $e^{-k^2/k_D^2(x)}$ である。

# %%
def amplitude(T0, T1, res, x):
    Rs = rec._Rs(x)
    return np.sqrt((T0 + (1 + Rs) * res["Psi"](x)) ** 2 + 3 * (1 + Rs) * T1 ** 2)


ks = np.linspace(0.02, 0.26, 25)
positions = (("$x_*-0.15$", xs - 0.15, COLORS[0]), ("$x_*$", xs, COLORS[1]))
ratio = np.empty((2, len(ks)))
for i, km in enumerate(ks):
    res = solver.solve(km / Mpc)
    xe = np.array([q[1] for q in positions])
    I0, I1 = analytic.ideal_fluid_mode(solver, res, xe)
    ratio[:, i] = (amplitude(res["Theta0"](xe), res["Theta1"](xe), res, xe)
                   / amplitude(I0, I1, res, xe))
fig, ax = plt.subplots()
print("k [1/Mpc]   " + "        ".join(f"{t:>12s}: 数値 / 式" for t in ("x*-0.15", "x*")))
pred = np.empty_like(ratio)
for j, (text, xe, c) in enumerate(positions):
    kD = float(analytic.damping_wavenumber(bg, rec, xe)[0]) * Mpc
    pred[j] = np.exp(-(ks / kD) ** 2)
    ax.semilogy(ks, ratio[j], "o", color=c, ms=4.5, label=f"numerical at {text}")
    ax.semilogy(ks, pred[j], color=c, label=rf"$e^{{-k^2/k_D^2}}$, $k_D={kD:.3f}$")
for i in (3, 8, 13, 18, 23):
    print(f"{ks[i]:6.2f}     " + "        ".join(f"{ratio[j, i]:8.3f} / {pred[j, i]:.3f}" for j in (0, 1)))
ok = ks < 0.2
err = np.abs(ratio[0] / pred[0] - 1)[ok].max()
print(f"k < 0.2 での最大のずれ: x*-0.15 で {err:.0%}, x* で {np.abs(ratio[1] / pred[1] - 1)[ok].max():.0%}")
assert err < 0.20
ax.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
ax.set_ylabel("damping factor (full / ideal fluid)")
ax.legend(loc="lower left")
save("NB7_03_damping")
plt.show()

# %% [markdown]
# **何を読み取るか** 再結合の直前までは、拡散の式が 10% 以内で成り立つ。$x_*$ では式が減衰を大きく見積もる。
# 式は「平均自由行程 $\ll$ 波長」を仮定した展開なので、光子が離れ始めると $1/\dot\tau$ が急に伸び、
# 積分だけが先に増えてしまう。$k_D(x_*)$ は尾の始まる場所の目安として使い、振幅の計算には使わない。

# %% [markdown]
# ## F7.4 音地平線と拡散長の成長、ピーク位置の予言

# %%
x = np.linspace(-12, xs + 0.1, 600)
a = np.exp(x)
fig, ax = plt.subplots()
for y_, c, text in ((const.c / bg.Hp(x), MUTED, r"$c/\mathcal{H}$"), (rec.r_s(x), COLORS[0], "$r_s$"),
                    (1 / analytic.damping_wavenumber(bg, rec, x), COLORS[1], "$1/k_D$")):
    ax.loglog(a, y_ / Mpc, color=c, label=text)
ax.axvline(np.exp(xs), color=MUTED, lw=0.9)
ax.annotate("$a_*$", (np.exp(xs), 0.02), xytext=(-18, 0), textcoords="offset points")
ax.set_xlim(a[0], a[-1])
ax.set_xlabel("$a$")
ax.set_ylabel("comoving length [Mpc]")
ax.legend(loc="upper left")
save("NB7_04_scales")
plt.show()
rs, kD = float(rec.r_s(xs)) / Mpc, analytic.silk_scale(bg, rec) * Mpc
chi = float(bg.comoving_distance(xs)) / Mpc
lA = analytic.acoustic_scale(bg, rec)
print(f"r_s = {rs:.1f} Mpc,  chi_* = {chi:.0f} Mpc,  l_A = {lA:.1f},  "
      f"k_D = {kD:.3f} /Mpc (拡散の波長 2pi/k_D = {2 * np.pi / kD:.0f} Mpc),  l_D = k_D chi_* = {kD * chi:.0f}")

num, _ = analytic.spectrum_peaks(read_spectrum("fiducial")["ell"], read_spectrum("fiducial")["TT"])
pr, sh = analytic.peak_positions(bg, rec), analytic.peak_shifts(bg, rec)
print("\n m   m*l_A    位相のずれ phi_m    予言 l_A(m-phi_m)   数値    差")
for m in range(3):
    print(f"{m + 1:2d}   {(m + 1) * lA:6.1f}       {sh[m]:.3f}             {pr[m]:6.1f}         {num[m]:4d}   {pr[m] - num[m]:+.1f}")
    assert abs(pr[m] - num[m]) < 10

# %% [markdown]
# **何を読み取るか** $m\,\ell_A$ だけでは 80 ほど大きすぎる。ずれ $\phi_m\simeq0.2$〜$0.3$ のうち、放射の駆動で
# 振動が先に進むぶんは 0.1 強で、残りは射影のにじみと早期 ISW による（本文 12.2）。Doran & Lilley (2002) のフィット式で
# $\phi_m$ を引くと、差は 1〜2 になる。
# 仮定が違う宇宙でも使えるかは、NB6 の $z_*$ や $\Omega_ch^2$ を動かした例で確かめられる。

# %% [markdown]
# ## F7.5 Sachs–Wolfe プラトー
#
# $\int_0^\infty j_\ell^2(u)\,du/u=1/[2\ell(\ell+1)]$（付録B）と $\Theta_\ell\simeq\frac13\Psi j_\ell$、
# 物質優勢の $\Psi=-\frac35\mathcal R$ から、$n_s=1$ なら $\mathcal D_\ell=A_sT_0^2/25$ の一定値になる。
# $n_s\ne1$ では $u^{n_s-2}$ の重みがつき、Gamma 関数で書ける。

# %%
T0 = p.T_CMB * 1e6
flat = p.A_s * T0 ** 2 / 25


def plateau(l, n):
    """D_l = 4 pi (A_s/25)(k_p chi)^{1-n} l(l+1)/2pi * int j_l^2 u^{n-2} du"""
    I = np.sqrt(np.pi) / 4 * gamma((3 - n) / 2) * gamma(l + (n - 1) / 2) \
        / (gamma((4 - n) / 2) * gamma(l + (5 - n) / 2))
    return 2 * l * (l + 1) * I * flat * (p.k_pivot * chi) ** (1 - n)


assert np.isclose(plateau(10., 1.0), flat)          # n = 1 で一定値に戻る
tm = read_spectrum("terms_fiducial")
r = solver.solve(8e-4 / Mpc)
boost = float((r["Theta0"](xs) + r["Psi"](xs)) / -0.2)     # 物質優勢の極限 -R/5 との比
fig, ax = plt.subplots()
sel = tm["ell"] <= 40
ax.semilogx(tm["ell"][sel], tm["TT"][sel], color=INK, lw=2.2, label="numerical, total")
ax.semilogx(tm["ell"][sel], tm["sw"][sel], color=COLORS[0], label="numerical, SW term alone")
ll = tm["ell"][sel]
ax.semilogx(ll, plateau(ll, p.n_s), "--", color=COLORS[1], label=r"analytic, $n_s=0.965$")
ax.semilogx(ll, plateau(ll, p.n_s) * boost ** 2, ":", color=COLORS[1], label="analytic, radiation corrected")
ax.axhline(flat, color=MUTED, lw=1, ls="-.", label=r"$A_sT_0^2/25$ ($n_s=1$)")
ax.set_ylim(0, 2000)
ax.set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell\ [\mu\mathrm{K}^2]$")
ax.legend(loc="upper left", fontsize=9.5)
save("NB7_05_sw_plateau")
plt.show()
i = list(tm["ell"]).index(10)
print(f"A_s T0^2/25 = {flat:.0f} uK^2;  傾き込み l=10: {plateau(10., p.n_s):.0f}")
print(f"(Theta0+Psi)(x_*) / (-R/5) = {boost:.3f}  -> 補正後 {plateau(10., p.n_s) * boost ** 2:.0f}")
print(f"数値 l=10: SW 項 {tm['sw'][i]:.0f},  全体 {tm['TT'][i]:.0f}")

# %% [markdown]
# **何を読み取るか** 解析値は桁と平らさを正しく与える。数値の SW 項が大きいのは、$z_*$ で放射が残っていて
# $|\Theta_0+\Psi|$ が $\mathcal R/5$ より大きいからで、それを補正すると近づく。全体では ISW と Doppler の寄与が重なり、
# $\ell\simeq30$ から先は音響ピークへの上り坂になる。
#
# ## 【課題】
# 1. WKB の駆動項から $\Psi$ だけを残し $\Phi$ を落とすと、何が失われるか確かめよ。
# 2. $k_D$ の式の $16/15$ を $8/9$（偏光なし）に変えると $k_D$ は何 % 変わるか。
# 3. NB6 の `omegac_0.108`, `omegac_0.132` で、ピーク位置の予言が成り立つか調べよ。
#
# **本文との対応**: 演習 8-2, 9-3, 12-2。
