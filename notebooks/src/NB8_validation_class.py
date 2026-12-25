# %% [markdown]
# # NB8 — CLASS との比較と収束テスト
#
# **対応する本文**: 第14章　/　**所要時間**: 1分（計算済みスペクトルを読む）
#
# **学習目標**
# 1. 同じ仮定のもとで `cmbcore` を CLASS と比べ、差がどこから来るかを説明する
# 2. 数値パラメータ（$\ell_{\max}$, $n_k$, 許容誤差）を振り、結果が収束していることを示す
# 3. 計算時間の内訳を測る
#
# 比較は2つ行う。
#
# | 設定 | CLASS 側の物理 | 目的 |
# |---|---|---|
# | A | レンズなし、再電離なし、質量ゼロの $\nu$、ヘリウム $Y_p=0.01$（CLASS が許す最小値） | 同一仮定での検証 |
# | B | レンズあり、$\tau=0.054$、BBN のヘリウム量 | 省略した物理の大きさを知る |

# %%
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from cmbcore import (Params, BackgroundCosmology, Recombination, PerturbationSolver,
                     PowerSpectrum, analytic)
from cmbcore import constants as const
from cmbcore.io import read_spectrum
from cmbcore.spectrum import default_ells, k_grid
from cmbcore.plotstyle import use_style, save, label, ramp, COLORS, INK, MUTED, FAINT

use_style()
fid = read_spectrum("fiducial")
ell = fid["ell"]
L = np.arange(2, 1501)
A = read_spectrum("settingA_fiducial", "class")
B = read_spectrum("settingB_fiducial", "class")


def at(run, key="TT", l=ell):
    return np.interp(l, run["ell"], run[key])


# %% [markdown]
# ## 背景と再結合の量

# %%
p = Params.fiducial()
bg = BackgroundCosmology(p)
rec = Recombination(bg, p)
mine = {"z_star": rec.z_star(), "rs_star": float(rec.r_s(rec.x_star())) / const.Mpc,
        "100*theta_star": analytic.theta_star(bg, rec)}
print(f"{'':16s}{'cmbcore':>10s}{'CLASS A':>10s}{'相対差':>10s}")
for key, v in mine.items():
    ref = A["meta"][key]
    print(f"{key:16s}{v:10.4f}{ref:10.4f}{v / ref - 1:+10.2%}")
    assert abs(v / ref - 1) < 5e-3

# %% [markdown]
# ## F8.1 相対差（設定A）
#
# 許容帯は `00_README.md` §5 の完成の定義（$\ell\le1000$ で 3%、全体で 5%）。

# %%
rel = fid["TT"] / at(A) - 1
norm = np.sqrt(at(A) * at(A, "EE"))
diffs = {"TT": rel, "EE": fid["EE"] / at(A, "EE") - 1, "TE": (fid["TE"] - at(A, "TE")) / norm}
fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
for ax, (key, d), c in zip(axes, diffs.items(), COLORS):
    if key == "TT":
        ax.fill_between([2, 1000], -3, 3, color="#eef4fc", lw=0, label="tolerance")
        ax.fill_between([1000, 1500], -5, 5, color="#eef4fc", lw=0)
        ax.set_ylim(-6, 6)
    ax.plot(ell, 100 * d, color=c, marker="o", ms=2.5, lw=1.2)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_ylabel(f"{key}: difference [%]")
axes[0].legend(loc="lower left")
axes[2].annotate(r"normalized by $\sqrt{C^{TT}C^{EE}}$", (0.02, 0.06), xycoords="axes fraction",
                 fontsize=10.5)
axes[-1].set_xscale("log")
axes[-1].set_xlim(2, 1500)
axes[-1].set_xlabel(r"$\ell$")
fig.align_ylabels(axes)
fig.tight_layout()
save("NB8_01_class_difference")
plt.show()
for key, d in diffs.items():
    print(f"{key}: 最大 |差| = {np.abs(d).max():.2%} (l={ell[np.abs(d).argmax()]:.0f}),  "
          f"中央値 {np.median(np.abs(d)):.2%},  l>=30 の最大 {np.abs(d)[ell >= 30].max():.2%}")
assert np.abs(rel).max() < 0.05 and np.abs(rel)[ell <= 1000].max() < 0.03

# %% [markdown]
# ### 残った差はどこから来るか
#
# `cmbcore` は Peebles の3準位模型を、CLASS は多準位を考慮した HyRec/RECFAST を使う。電離度を比べると、
# 再結合の主要部分（$z\simeq900$）は 2% 以内で一致し、残留電離度は `cmbcore` のほうが 7〜18% 多い。

# %%
th = read_spectrum("ionization_A", "class")
print("   z     X_e(cmbcore)   X_e(CLASS)    比")
for z in (1200, 1100, 1000, 900, 700, 500, 100):
    a_, b_ = float(rec.Xe(-np.log(1 + z))), th["Xe"][th["z"] == z][0]
    print(f"{z:5d}    {a_:.4e}     {b_:.4e}    {a_ / b_:.3f}")

# %% [markdown]
# **何を読み取るか** TT の差は許容帯の 1/3 以下。EE は低 $\ell$ でだけ 10% を超えるが、その信号は再電離なしでは
# $10^{-5}\ \mu{\rm K}^2$ 程度しかなく、再結合後に残った電子の散乱が決めている。残留電離度の差がそのまま現れる場所である。
# 再電離を入れると、この領域は何桁も大きいバンプに隠れる。

# %% [markdown]
# ## 設定B: 省いた物理の大きさ

# %%
fig, ax = plt.subplots()
tau = read_spectrum("tau_0.054")
ax.plot(L, 100 * (at(B, l=L) / CubicSpline(tau["ell"], tau["TT"])(L) - 1), color=COLORS[1],
        label=r"CLASS B / cmbcore ($\tau=0.054$)")
ax.plot(L, 100 * (at(A, l=L) / CubicSpline(ell, fid["TT"])(L) - 1), color=COLORS[0],
        label="CLASS A / cmbcore")
ax.axhline(0, color=INK, lw=0.7)
ax.set_xlim(2, 1500)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel("TT difference [%]")
ax.legend(loc="lower left")
save("NB8_02_neglected_physics")
plt.show()

# %% [markdown]
# **何を読み取るか** レンズ効果とヘリウムを省いた影響は $\ell\lesssim500$ で 3% 以下、$\ell=1500$ で 15% ほど。
# 本書の目的（山の位置と高さの物理）には足りるが、Planck のデータからパラメータを決めるには両方が要る。

# %% [markdown]
# ## F8.2 収束テスト
#
# 1つずつ設定を変えて TT の相対変化を見る。基準は $\ell_{\max}=8,\ n_k=150$, rtol $=10^{-8}$。

# %%
base = read_spectrum("base150")["TT"]
panels = [("multipole cutoff", [(r"$\ell_{\max}=6$", "conv_lmax6"), (r"$\ell_{\max}=12$", "conv_lmax12")]),
          ("$k$ grid", [("$n_k=200$", "fiducial"), ("$n_k=250$", "conv_nk250"), ("$n_k=400$", "conv_nk400")]),
          ("ODE tolerance", [("rtol $=10^{-6}$", "conv_rtol1e-6")])]
fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
print("設定                  最大の変化     l")
worst = {}
for ax, (title, runs) in zip(axes, panels):
    for (text, name), c in zip(runs, COLORS):
        d = read_spectrum(name)["TT"] / base - 1
        ax.plot(ell, 100 * d, color=c, label=text, lw=1.3)
        worst[name] = np.abs(d).max()
        print(f"{name:20s} {worst[name]:.2e}   {ell[np.abs(d).argmax()]:6.0f}")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=3)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.set_ylabel("change [%]")
axes[-1].set_xlabel(r"$\ell$")
axes[-1].set_xlim(2, 1500)
fig.align_ylabels(axes)
fig.tight_layout()
save("NB8_03_convergence")
plt.show()
assert max(worst.values()) < 0.01

# %% [markdown]
# **何を読み取るか** どの設定も許容の 1% に収まる。一番効くのは階層の打ち切り $\ell_{\max}$ で 0.5% 弱、
# $k$ グリッドと許容誤差はその 1/40 以下である。源関数は $k$ について滑らかなので、150 点を補間すれば足りる。

# %% [markdown]
# ## F8.3 計算時間の内訳
#
# 1プロセスで測り、$n_k=200$・全 $\ell$ の場合に換算する。

# %%
ncpu = os.cpu_count()
t = {}
s = time.perf_counter()
bg = BackgroundCosmology(p)
t["background"] = time.perf_counter() - s
s = time.perf_counter()
rec = Recombination(bg, p)
t["recombination"] = time.perf_counter() - s
ps = PowerSpectrum(p)
ks = k_grid(nk=200) / const.Mpc
pick = ks[5::25]
s = time.perf_counter()
_, xl, S = ps.sources(pick, nproc=1)
t["perturbations + source"] = (time.perf_counter() - s) * len(ks) / len(pick)
ells = default_ells()
some = ells[5::15]
kf = ps._fine_k_grid(ks)
S_all = CubicSpline(np.log(pick), S, axis=0)(np.log(np.clip(ks, pick[0], pick[-1])))
s = time.perf_counter()
for l in some:                      # 1本ずつ渡すと逐次に計算される
    ps.los_integral([l], ks, xl, S_all, nproc=1)
t["line of sight"] = (time.perf_counter() - s) * len(ells) / len(some)
fig, ax = plt.subplots(figsize=(7, 2.6))
names = list(t)[::-1]
ax.barh(names, [t[n] for n in names], color=COLORS[0], height=0.55)
for n in names:
    ax.annotate(f"{t[n]:.1f} s", (t[n], n), xytext=(5, 0), textcoords="offset points", va="center")
ax.set_xlim(0, 1.18 * max(t.values()))
ax.set_xlabel("CPU time on one core [s]")
ax.grid(axis="y", visible=False)
save("NB8_04_timing")
plt.show()
print(f"1コアの合計 {sum(t.values()):.0f} s,  この機械の {ncpu} コアで並列化すれば約 "
      f"{sum(t.values()) / ncpu:.0f} s")

# %% [markdown]
# **何を読み取るか** 時間のほとんどは摂動の積分と視線積分で、どちらも $k$ または $\ell$ ごとに独立だから並列化が効く。
# 視線積分法を使わずに $\ell=1500$ までの階層を解くと、変数の数が約 100 倍になる。
#
# ## 【課題】
# 1. $k_{\max}$ を $0.35$ から $0.15\ {\rm Mpc}^{-1}$ に下げると、どの $\ell$ から誤差が 1% を超えるか。
# 2. CLASS の `YHe` を 0.01 から 0.245 に変え、高 $\ell$ の変化を $k_D$ の変化から説明せよ。
# 3. ニュートリノの $\ell_{\max}^\nu$ だけを変えて収束を調べよ。
#
# **本文との対応**: 演習 14-1, 14-2, 14-3。
