# %% [markdown]
# # NB3 — 1つの波数を追う
#
# **対応する本文**: 第6〜9章　/　**所要時間**: 3分
#
# **学習目標**
# 1. 光子とバリオンが一緒に振動し、再結合で別れる様子を見る
# 2. 波数によって「凍結」「振動」「減衰」が分かれる理由を、地平線と拡散長で説明する
# 3. ポテンシャルの減衰と曲率ゆらぎ $\mathcal R$ の保存を確認する
#
# F3.1〜F3.6 は Callin (2006) 系の標準計算の再現で、スライドと同じ旧 WMAP パラメータ
# `Params.callin2006()`（$\Omega_b=0.046,\ \Omega_{\rm CDM}=0.224,\ h=0.7,\ n_s=1$）を使う。
# Callin とスライドが $\Omega_m$ と書く 0.224 は CDM だけの密度で、バリオンは含まない
# （$\Omega_\Lambda=0.72995$ から分かる）。本書の $\Omega_m$ では $0.270$ にあたる。

# %%
import numpy as np
import matplotlib.pyplot as plt
from cmbcore import Params, BackgroundCosmology, Recombination, PerturbationSolver
from cmbcore import constants as const
from cmbcore.plotstyle import use_style, save, label, ramp, COLORS, INK, MUTED

use_style()


def setup(params):
    bg = BackgroundCosmology(params)
    rec = Recombination(bg, params)
    return params, bg, rec, PerturbationSolver(bg, rec, params)


p, bg, rec, solver = setup(Params.callin2006())
x = np.linspace(-16, 0, 6000)
a = np.exp(x)
a_star = np.exp(rec.x_star())
modes = {n: solver.solve(n * p.H0 / const.c) for n in (10, 100, 1000, 10000)}
print(f"z_* = {rec.z_star():.0f}, z_eq = {bg.z_eq():.0f}")


def mark_star(ax, y=0.97):
    ax.axvline(a_star, color=MUTED, lw=0.9)
    ax.annotate(r"$a_*$", (a_star, y), xycoords=("data", "axes fraction"),
                xytext=(4, 0), textcoords="offset points", va="top", fontsize=10.5)


# %% [markdown]
# ## F3.1 光子の単極子 $\Theta_0$（$k=1000H_0/c$, スライド p.19）

# %%
r = modes[1000]
fig, ax = plt.subplots()
ax.semilogx(a, r["Theta0"](x))
mark_star(ax)
ax.set_xlim(1e-6, 1)
ax.set_xlabel("$a$")
ax.set_ylabel(r"$\Theta_0$")
save("NB3_01_theta0")
plt.show()

# %% [markdown]
# **何を読み取るか** $a\simeq10^{-5}$ で地平線に入るまで一定、入った直後に駆動されて振幅が増し
# （本文 8.4）、再結合まで一定に近い振幅で振動する。再結合後は圧力の相手を失い、自由に流れて
# 単極子は急速に消える。

# %% [markdown]
# ## F3.2 バリオン密度 $\delta_b$（スライド p.20）

# %%
fig, ax = plt.subplots()
db = r["delta_b"](x)
ax.semilogx(a, db)
ax.set_yscale("symlog", linthresh=5)
mark_star(ax, 0.75)
ax.set_xlim(1e-6, 1)
ax.set_xlabel("$a$")
ax.set_ylabel(r"$\delta_b$  (linear below 5, log above)")
save("NB3_02_delta_b")
plt.show()

# %% [markdown]
# **何を読み取るか** 再結合前は $\Theta_0$ と同じ振動、再結合後は光子の圧力から解放され、CDM の
# 井戸に落ちて単調に増える。

# %% [markdown]
# ## F3.3 $\Theta_0$ と $\delta_b$ の同期、電離度との重ね合わせ（スライド p.21–22）
#
# 断熱ゆらぎと強結合から $\delta_b\simeq3\Theta_0$（$\delta_\gamma=4\Theta_0$, $\delta_b=\frac34\delta_\gamma$）。
# 左軸と右軸の目盛りを 1:3 に固定して描く。

# %%
fig, (u, d) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1]})
w = u.twinx()
h1, = u.semilogx(a, r["Theta0"](x), color=COLORS[0], label=r"$\Theta_0$ (left)")
h2, = w.semilogx(a, db, "--", color=COLORS[1], label=r"$\delta_b$ (right)")
u.set_ylim(-1.7, 1.7)
w.set_ylim(-5.1, 5.1)
w.grid(False)
w.spines["right"].set_visible(True)
u.set_ylabel(r"$\Theta_0$")
w.set_ylabel(r"$\delta_b$")
u.legend(handles=[h1, h2], loc="upper left")
d.semilogx(a, rec.Xe(x), color=INK)
d.set_ylabel(r"$X_e$")
d.set_xlabel("$a$")
d.set_xlim(1e-6, 1e-2)
for ax in (u, d):
    ax.axvline(a_star, color=MUTED, lw=0.9)
save("NB3_03_synchronous")
plt.show()
before = (a > 1e-6) & (a < 6e-4)
print("再結合前の |delta_b - 3 Theta_0| の最大値 / |delta_b| の最大値 = %.3f"
      % (np.abs(db - 3 * r["Theta0"](x))[before].max() / np.abs(db[before]).max()))

# %% [markdown]
# **読み取り問い** 同期は $X_e$ がいくつまで続くか。なぜ $X_e$ が 0.1 でも光子は離れ始めるか？
#
# <details><summary>答え</summary>
# $X_e\simeq0.9$ 前後まで。平均自由行程は $1/n_e$ に比例し、$k=1000H_0/c$ の波長がそれより
# 十分長い間だけ結合が保たれる。$X_e$ が下がると、まず短波長のモードから離れていく。
# </details>

# %% [markdown]
# ## F3.4 超地平線の凍結と Silk 減衰（スライド p.23）

# %%
fig, ax = plt.subplots()
for (n, c) in ((10, COLORS[2]), (1000, COLORS[0]), (10000, COLORS[1])):
    ax.semilogx(a, modes[n]["Theta0"](x), color=c, lw=1.0 if n == 10000 else 1.7,
                label=rf"$k={n}\,H_0/c$")
mark_star(ax)
ax.set_xlim(1e-7, 1)
ax.set_xlabel("$a$")
ax.set_ylabel(r"$\Theta_0$")
ax.legend(loc="lower left")
save("NB3_04_scales")
plt.show()
at = lambda n, z: float(modes[n]["Theta0"](-np.log(1 + z)))
zs = rec.z_star()
print(f"k=10:    Theta0 の変化 (z=1e6 -> z_*) = {at(10, zs) - at(10, 1e6):+.3f} "
      f"({at(10, zs) / at(10, 1e6) - 1:+.0%})")
P10 = lambda z: float(modes[10]["Phi"](-np.log(1 + z)))
print(f"         -(Phi の変化)                = {P10(1e6) - P10(zs):+.3f}")
xr = np.linspace(-9, rec.x_star(), 4000)
late = xr > rec.x_star() - 0.3
osc = np.abs(modes[10000]["Theta0"](xr) + modes[10000]["Psi"](xr))
print(f"k=10^4:  再結合直前の振幅 / それ以前の最大振幅 = {osc[late].max() / osc.max():.1e}")

# %% [markdown]
# **何を読み取るか** $k=10H_0/c$ は再結合時にまだ地平線の外なので振動しない。わずかな増加は
# $\Theta_0'=-\Phi'$、つまり放射優勢から物質優勢へ移るときのポテンシャルの低下をそのまま写したものである。$k=10^4H_0/c$ は拡散長より短いので、再結合を待たず消える。

# %% [markdown]
# ## F3.5 CDM の成長開始（スライド p.25）

# %%
fig, ax = plt.subplots()
for n, c in zip((10, 100, 1000), ramp(3)):
    ax.loglog(a, np.abs(modes[n]["delta_c"](x)), color=c, label=rf"$k={n}\,H_0/c$")
    k = n * p.H0
    a_in = np.exp(x[np.argmax(bg.Hp(x) < k)])
    ax.plot(a_in, abs(float(modes[n]["delta_c"](np.log(a_in)))), "o", color=c, ms=6)
ax.axvline(1 / (1 + bg.z_eq()), color=MUTED, lw=0.9)
label(ax, 1.15 / (1 + bg.z_eq()), 1.2, r"$a_{\rm eq}$")
ax.set_xlim(1e-6, 1)
ax.set_xlabel("$a$")
ax.set_ylabel(r"$|\delta_c|$   (dots: horizon entry)")
ax.legend()
save("NB3_05_delta_c")
plt.show()
for n in (100, 1000):
    s = np.gradient(np.log(np.abs(modes[n]["delta_c"](x))), x)
    print(f"k={n}: 成長指数 dln(delta_c)/dln(a) at a=0.05: {np.interp(np.log(.05), x, s):.2f}")

# %% [markdown]
# **何を読み取るか** 小さいスケールほど早く地平線に入り、成長を始める。ただし放射優勢期の成長は対数的で、
# $\propto a$ になるのは等密度の後である。

# %% [markdown]
# ## F3.6 多重極 $\Theta_{0,1,2}$（スライド p.26）

# %%
fig, ax = plt.subplots()
for l, c in zip((0, 1, 2), COLORS):
    ax.semilogx(a, r[f"Theta{l}"](x), color=c, label=rf"$\Theta_{l}$")
mark_star(ax)
ax.set_xlim(1e-6, 1e-1)
ax.set_xlabel("$a$")
ax.set_ylabel(r"$\Theta_\ell$")
ax.legend(loc="lower left")
save("NB3_06_multipoles")
plt.show()

# %% [markdown]
# **何を読み取るか** $\Theta_1$（速度）は $\Theta_0$（密度）と 1/4 周期ずれる。$\Theta_2$（異方性応力）は散乱で
# 抑えられ、再結合で初めて立ち上がる。

# %% [markdown]
# ## F3.7 ポテンシャル $\Phi,\Psi$（fiducial 宇宙）
#
# 規格化は $\mathcal R=1$。ここから先は fiducial パラメータに戻す。

# %%
p, bg, rec, solver = setup(Params.fiducial())
a_star = np.exp(rec.x_star())
modes = {n: solver.solve(n * p.H0 / const.c) for n in (0.5, 10, 100, 1000)}
fig, ax = plt.subplots()
for n, c in zip((10, 100, 1000), ramp(3)):
    ax.semilogx(a, modes[n]["Phi"](x), color=c, label=rf"$k={n}\,H_0/c$")
    ax.semilogx(a, -modes[n]["Psi"](x), "--", color=c, lw=1.2)
ax.plot([], [], color=INK, label=r"$\Phi$")
ax.plot([], [], "--", color=INK, lw=1.2, label=r"$-\Psi$")
ax.axvline(1 / (1 + bg.z_eq()), color=MUTED, lw=0.9)
label(ax, 1.15 / (1 + bg.z_eq()), 0.7, r"$a_{\rm eq}$")
ax.set_xlabel("$a$")
ax.set_ylabel(r"$\Phi,\ -\Psi$")
ax.legend(loc="lower left")
save("NB3_07_potentials")
plt.show()
P = modes[0.5]["Phi"]
print("超地平線モードの Phi(物質優勢)/Phi(放射優勢) = %.4f （解析値 9/10 x (1+4f/15)補正 = %.4f）"
      % (float(P(-4.0)) / float(P(-17.0)), 0.6 / ((1 + .4 * p.f_nu) / (1.5 + .4 * p.f_nu))))

# %% [markdown]
# **読み取り問い** 早い時期に $\Phi\ne-\Psi$ なのはなぜか。差がなくなるのはいつか？
#
# <details><summary>答え</summary>
# 自由に流れるニュートリノの四重極（異方性応力）が源になる。放射が主役でなくなる
# $a_{\rm eq}$ 以降は源が薄まり、$\Phi=-\Psi$ に近づく。
# </details>

# %% [markdown]
# ## 図7.2 曲率ゆらぎ $\mathcal R$ の保存
#
# $\mathcal R=\Phi+\dfrac{\mathcal H}{ck}v$（$v$ は $\rho+p$ で重み付けした全速度。本書の符号規約）。
# 超地平線では放射・物質・$\Lambda$ のどの時代でも変わらず、これが $\mathcal P_\mathcal R$ で規格化できる根拠になる。

# %%
def curvature(res, n):
    A = np.exp(x)
    wts = [p.Omega_c / A**3, p.Omega_b / A**3,
           4 / 3 * p.Omega_gamma / A**4, 4 / 3 * p.Omega_nu / A**4]
    vs = [res["v_c"](x), res["v_b"](x), -3 * res["Theta1"](x), -3 * res["N1"](x)]
    return res["Phi"](x) + bg.Hp(x) / (n * p.H0) * sum(w_ * v for w_, v in zip(wts, vs)) / sum(wts)


fig, ax = plt.subplots()
for n, c in zip((0.5, 10, 100), COLORS):
    ax.semilogx(a, curvature(modes[n], n), color=c, label=rf"$\mathcal{{R}},\ k={n}\,H_0/c$")
    ax.semilogx(a, modes[n]["Phi"](x), ":", color=c, lw=1.3)
ax.plot([], [], ":", color=INK, lw=1.3, label=r"$\Phi$ (same $k$)")
for n, c in zip((10, 100), COLORS[1:]):
    a_in = a[np.argmax(bg.Hp(x) < n * p.H0)]
    ax.plot(a_in, np.interp(np.log(a_in), x, curvature(modes[n], n)), "o", color=c, ms=6)
ax.set_ylim(-0.5, 1.15)
ax.set_xlabel("$a$")
ax.set_ylabel(r"$\mathcal{R}$ (solid), $\Phi$ (dotted);  dots: horizon entry")
ax.legend(loc="lower left")
save("NB3_08_curvature")
plt.show()
R = curvature(modes[0.5], 0.5)
early = x < -2
print(f"k=0.5 H0/c: max|R-1| (a < 0.13) = {np.abs(R - 1)[early].max():.1e}")
assert np.abs(R - 1)[early].max() < 5e-3

# %% [markdown]
# ## 検収: tight coupling 切替での連続性（跳び < 1%）

# %%
print("k [1/Mpc]   x_tc     Theta0    Theta1    v_b")
for km in (0.05, 0.1, 0.2):
    s = solver.solve(km / const.Mpc)
    X = s.x
    i = np.searchsorted(X, solver._x_tc_end(s.k), side="right")
    row = []
    for nm in ("Theta0", "Theta1", "v_b"):
        y = s[nm](X)
        L_, R_ = (np.polyval(np.polyfit(X[q] - X[i - 1], y[q], 3), 0)
                  for q in (slice(i - 4, i), slice(i, i + 4)))
        row.append(abs(L_ - R_) / np.abs(y[i - 150:i + 150]).max())
    assert max(row) < 0.01
    print(f"{km:6.2f}   {X[i - 1]:8.3f}  " + "  ".join(f"{v:.1e}" for v in row))

# %% [markdown]
# ## 【課題】
# 1. $k=3000H_0/c$ のモードを F3.4 に加え、振動回数と減衰の中間的な姿を確かめよ。
# 2. `Params(Omega_b=0.02/0.674**2)` と `0.03/0.674**2` で $\Theta_0+\Psi$ の振動の中心がどうずれるか比べよ。
# 3. `lmax=4` の `PerturbationSolver` で $\Theta_0$ が今日までにどれだけ変わるか調べよ。
#
# **本文との対応**: 演習 6-3, 7-2, 8-3, 9-2。
