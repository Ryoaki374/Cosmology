# %% [markdown]
# # NB5 — 角度パワースペクトル
#
# **対応する本文**: 第11〜12章　/　**所要時間**: 1分（計算済みスペクトルを読む。再計算は下のセル）
#
# **学習目標**
# 1. 数値で求めた $\mathcal D_\ell$ を Planck 2018 の実測と比べる
# 2. 全体を Sachs–Wolfe / Doppler / 早期 ISW / 後期 ISW に分け、どの山がどの物理かを言えるようになる
# 3. ピークの位置と高さを自動で読み取り、CLASS と照合する
# 4. 「過去の宇宙の観測者」が見るスペクトルを考える
#
# スペクトルは `scripts/make_spectra.py` が `cmbcore` で計算した CSV を読む。1本あたり約40秒で、
# `python scripts/make_spectra.py fiducial --force` とすれば計算し直せる。手元で計算する最小例:
#
# ```python
# from cmbcore import Params, PowerSpectrum
# ells, Dl = PowerSpectrum(Params.fiducial()).dls()
# ```

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.interpolate import CubicSpline
from cmbcore import Params, BackgroundCosmology, Recombination, analytic
from cmbcore.io import read_spectrum, ROOT
from cmbcore.plotstyle import (use_style, save, label, ramp, COLORS, SOURCE_COLORS,
                               INK, MUTED, FAINT)

use_style()
p = Params.fiducial()
bg = BackgroundCosmology(p)
rec = Recombination(bg, p)
fid = read_spectrum("fiducial")
ell = fid["ell"]


def fine(l, D):
    """計算した l の間をスプラインで結ぶ（D_l は l について滑らか）。"""
    L = np.arange(2, int(l[-1]) + 1)
    return L, CubicSpline(l, D)(L)


# %% [markdown]
# ## F5.1 Planck 2018 との比較
#
# 理論線には再電離 $\tau=0.054$ を入れた `cmbcore` の結果を使う。`cmbcore` に入れていない
# レンズ効果とヘリウム（$Y_p\simeq0.25$）は、高 $\ell$ のずれとして残るはずである。
# それを確かめるため、両方を入れた CLASS の結果との比（橙）を下段に重ねる。
# パラメータは Planck の最適値に固定し、ここでは何もフィットしていない。

# %%
data = np.loadtxt(ROOT / "notebooks/data/planck2018_tt_binned.csv", delimiter=",")
data = data[data[:, 0] <= 1500]
d = dict(zip(("l", "Dl", "err_minus", "err_plus"), data.T))
th = read_spectrum("tau_0.054")
L, D = fine(th["ell"], th["TT"])
lensed = read_spectrum("settingB_fiducial", "class")
fig, (u, v) = plt.subplots(2, 2, figsize=(8.4, 5.8), sharex="col", sharey="row",
                           gridspec_kw={"height_ratios": [2.6, 1], "width_ratios": [1, 2.2],
                                        "wspace": 0.04, "hspace": 0.08})
model = np.interp(d["l"], L, D)
model_lensed = np.interp(d["l"], lensed["ell"], lensed["TT"])
for ax in u:
    ax.errorbar(d["l"], d["Dl"], yerr=[d["err_minus"], d["err_plus"]], fmt="o", ms=3,
                color=MUTED, ecolor="#a9a9a9", elinewidth=0.9, label="Planck 2018")
    ax.plot(L, D, color=COLORS[0], label=r"cmbcore ($\tau=0.054$, unlensed)")
    ax.set_ylim(0, 6500)
for ax in v:
    ax.axhline(0, color=INK, lw=0.8)
    ax.errorbar(d["l"], d["Dl"] / model - 1, fmt="o", ms=3, color=COLORS[0], elinewidth=0.9,
                yerr=[d["err_minus"] / model, d["err_plus"] / model], label="unlensed (cmbcore)")
    ax.plot(d["l"], model_lensed / model - 1, color=COLORS[1], lw=1.4,
            label="lensed CLASS / cmbcore")
    ax.set_ylim(-0.21, 0.16)
u[0].set_xscale("log")
u[0].set_xlim(1.8, 30)
u[0].set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
u[0].xaxis.set_minor_locator(NullLocator())
u[1].set_xlim(30, 1500)
u[0].set_ylabel(r"$\mathcal{D}_\ell^{TT}\ [\mu\mathrm{K}^2]$")
v[0].set_ylabel("ratio $-1$")
u[1].legend(loc="upper right")
v[1].legend(loc="lower left", fontsize=9)
v[1].set_xlabel(r"$\ell$")
v[0].set_xlabel(r"$\ell$ (log)")
save("NB5_01_planck")
plt.show()
hi = d["l"] >= 30
sig = 0.5 * (d["err_minus"] + d["err_plus"])[hi]
for name, m in (("cmbcore, レンズなし", model), ("CLASS, レンズあり", model_lensed)):
    chi2 = np.sum(((d["Dl"] - m)[hi] / sig) ** 2)
    print(f"{name}: chi^2 = {chi2:.0f}  ({hi.sum()} 点, l=30-1500, 対角誤差のみ)")

# %% [markdown]
# **何を読み取るか** 山と谷の位置はフィットなしで合い、第1・第2ピークの高さも数 % で合う。
# $\ell\gtrsim700$ では実測が最大 15% ほど低い。その波打つ残差は橙線と重なるから、原因は
# `cmbcore` の誤りではなく、入れていないレンズ効果（山を削り谷を埋める）とヘリウム（電子が減って
# 拡散減衰が強まる）である。両方を入れると $\chi^2$ は点の数と同じ程度に下がる。
# $\ell<30$ の散らばりは cosmic variance である。
#
# **読み取り問い** レンズ効果はなぜ「山を低く、谷を高く」するのか？
#
# <details><summary>答え</summary>
# 手前の物質が光の向きを数分角ずらし、隣り合う $\ell$ の強さを混ぜる。平均化されるので山と谷の差が縮む
# （本文 12.7）。
# </details>

# %% [markdown]
# ## F5.2 ソース項別の分解
#
# 各項だけで $C_\ell$ を計算したもの。項どうしは干渉するので、足しても全体にはならない。
# ISW は $z=30$ で早期と後期に分けた。

# %%
tm = read_spectrum("terms_fiducial")
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.plot(*fine(tm["ell"], tm["TT"]), color=INK, lw=2.2, label="total")
for name, text in (("sw", r"$\Theta_0+\Psi+\Pi/4$ (SW)"), ("doppler", "Doppler"),
                   ("isw_early", "early ISW"), ("isw_late", "late ISW")):
    ax.plot(*fine(tm["ell"], tm[name]), color=SOURCE_COLORS[name], label=text)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(2, 1500)
ax.set_ylim(1, 1.2e4)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell\ [\mu\mathrm{K}^2]$")
ax.legend(loc="lower center", ncol=2, fontsize=9.5)
save("NB5_02_decomposition")
plt.show()
total = tm["TT"]
rest = total - tm["sw"] - tm["doppler"] - tm["isw_early"] - tm["isw_late"]
print("   l    合計     SW   Doppler  早期ISW  後期ISW  干渉（残り）")
for q in (2, 10, 100, 225, 325, 425, 550, 800):
    i = int(np.abs(ell - q).argmin())
    print(f"{ell[i]:5.0f}" + "".join(f"{v[i]:9.0f}" for v in
          (total, tm["sw"], tm["doppler"], tm["isw_early"], tm["isw_late"], rest)))

# %% [markdown]
# **何を読み取るか** 山は SW 項（圧縮と膨張）、谷を埋めるのは Doppler 項である。早期 ISW 単独の電力は小さいが、
# 第1ピークでは SW 項と同符号で干渉し、振幅の掛け算 $2\Theta_{\rm SW}\Theta_{\rm ISW}$ で効く。
# 後期 ISW は $\ell\lesssim10$ だけに現れる。

# %% [markdown]
# ## F5.3 cosmic variance
#
# 空は1枚しかないので、$C_\ell$ の推定には $\sqrt{2/(2\ell+1)}$ の相対誤差が必ず残る（本文 11.5）。

# %%
L0, D0 = fine(ell, fid["TT"])
cv = np.sqrt(2 / (2 * L0 + 1))
fig, ax = plt.subplots()
ax.fill_between(L0, D0 * (1 - cv), D0 * (1 + cv), color="#cfe2f8", lw=0,
                label=r"single $\ell$: $\pm\sqrt{2/(2\ell+1)}$")
cv30 = cv / np.sqrt(30)
m = L0 >= 30
ax.fill_between(L0[m], (D0 * (1 - cv30))[m], (D0 * (1 + cv30))[m], color=COLORS[0], lw=0,
                alpha=0.55, label=r"bins of $\Delta\ell=30$")
ax.plot(L0, D0, color=INK, lw=1.2)
ax.set_xscale("log")
ax.set_xlim(2, 1500)
ax.set_ylim(0, 7500)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell\ [\mu\mathrm{K}^2]$")
ax.legend(loc="upper left")
save("NB5_03_cosmic_variance")
plt.show()

# %% [markdown]
# ## F5.4 ピークの位置と高さ

# %%
cls = read_spectrum("settingA_fiducial", "class")
lp, hp = analytic.spectrum_peaks(ell, fid["TT"])
lc, hc = analytic.spectrum_peaks(cls["ell"], cls["TT"])
fig, ax = plt.subplots()
ax.plot(L0, D0, color=COLORS[0])
for n in range(3):
    ax.plot(lp[n], hp[n], "o", color=INK, ms=5)
    label(ax, lp[n], hp[n], rf"$\ell_{n + 1}={lp[n]}$", xytext=(0, 9),
          textcoords="offset points", ha="center")
ax.set_xlim(2, 1500)
ax.set_ylim(0, 7200)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell\ [\mu\mathrm{K}^2]$")
save("NB5_04_peaks")
plt.show()
rows = [("l_1", lp[0], lc[0], "220 +- 5"), ("l_2", lp[1], lc[1], "537 +- 10"),
        ("l_3", lp[2], lc[2], "812 +- 15"),
        ("l_2/l_1", lp[1] / lp[0], lc[1] / lc[0], "2.45 +- 0.05"),
        ("H_2/H_1", hp[1] / hp[0], hc[1] / hc[0], ""),
        ("H_3/H_1", hp[2] / hp[0], hc[2] / hc[0], "")]
print("量          cmbcore     CLASS    仕様の許容範囲")
for r in rows:
    print(f"{r[0]:8s} {r[1]:10.4g} {r[2]:10.4g}    {r[3]}")
assert abs(lp[0] - 220) <= 5 and abs(lp[1] - 537) <= 10 and abs(lp[2] - 812) <= 15

# %% [markdown]
# **何を読み取るか** 間隔は $\ell_A\simeq301$ に近いが、$\ell_1$ は 301 ではなく 220 に出る。ポテンシャルの
# 減衰が振動を少し先に進めることと、1つの波数が $\ell<k\chi_*$ にもにじむこと（射影）による。ずれの大きさは NB7 で計算する。

# %% [markdown]
# ## 偏光: TT・TE・EE

# %%
fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
for ax, s in zip(axes, ("TT", "TE", "EE")):
    ax.plot(*fine(ell, fid[s]), color=COLORS[0], label="cmbcore")
    ax.plot(cls["ell"], cls[s], "--", color=COLORS[1], lw=1.1, label="CLASS")
    ax.set_ylabel(rf"$\mathcal{{D}}_\ell^{{{s}}}\ [\mu\mathrm{{K}}^2]$")
    for n in range(3):
        ax.axvline(lp[n], color=FAINT, lw=1)
axes[1].axhline(0, color=INK, lw=0.7)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel(r"$\ell$   (grey lines: TT peaks)")
axes[0].set_xlim(2, 1500)
fig.align_ylabels(axes)
fig.tight_layout()
save("NB5_05_polarization")
plt.show()

# %% [markdown]
# **何を読み取るか** EE の山は TT の谷に来る。偏光を作る四重極は流体の速度勾配に比例し、速度は密度と
# 1/4 周期ずれているからである。

# %% [markdown]
# ## F5.5 過去の宇宙でのスペクトル（スライド p.33–34）
#
# 観測者を $a_{\rm obs}=0.1$ と $0.01$ の時代に置き、視線積分をその時刻で止める。
# 本節だけスライドと同じ `Params.callin2006()` を使う。Callin (2006) 系の標準計算の再現である。

# %%
fig, ax = plt.subplots()
q = Params.callin2006()
bq = BackgroundCosmology(q)
rq = Recombination(bq, q)
rs = float(rq.r_s(rq.x_star()))
print("a_obs   第1ピーク  180/l [deg]   予想 l_1(今日) x chi(a_obs)/chi(1)")
chi1 = bq.eta0 - float(bq.eta(rq.x_star()))
for (a_obs, tag), c in zip(((1.0, "1"), (0.1, "0p1"), (0.01, "0p01")), ramp(3)[::-1]):
    o = read_spectrum(f"obs_a{tag}")
    lo, Do = fine(o["ell"], o["TT"])
    ax.plot(lo, Do, color=c, label=rf"$a_{{\rm obs}}={a_obs:g}$")
    l1 = lo[np.argmax(Do)]
    if a_obs == 1.0:
        l_today = l1
    chi = float(bq.eta(np.log(a_obs))) - float(bq.eta(rq.x_star()))
    print(f"{a_obs:5g}   {l1:6d}     {180 / l1:6.2f}        {l_today * chi / chi1:6.1f}")
    ax.annotate(rf"$\ell_1={l1}$", (l1, Do.max()), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=10.5)
ax.set_xscale("log")
ax.set_xlim(2, 1500)
ax.set_ylim(0, 7500)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell\ [\mu\mathrm{K}^2]$ (units of today's $T_0$)")
ax.legend(loc="upper left")
save("NB5_06_past_observers")
plt.show()

# %% [markdown]
# **何を読み取るか** 過去の観測者にとって最終散乱面は近く、同じ音地平線が大きな角度に見える。
# 山は低 $\ell$ へ動き、位置は最終散乱面までの距離にほぼ比例する。
#
# **読み取り問い** 遠い未来（$a\to\infty$）では山はどこへ行くか？
#
# <details><summary>答え</summary>
# 加速膨張のため $\eta$ は有限の値に収束する。$\chi$ は今日の 1.3 倍ほどで頭打ちになり、$\ell_1$ は
# 300 弱より先へは動かない。
# </details>

# %% [markdown]
# ## 【課題】
# 1. $\Delta\ell=30$ のビンを使うとき、Planck が cosmic variance で決まる $\ell$ の範囲を見積もれ。
# 2. `terms_fiducial` を使い、第1ピークの高さのうち早期 ISW との干渉が占める割合を求めよ。
# 3. $a_{\rm obs}=0.5$ の観測者のスペクトルを `PowerSpectrum.los_integral(..., x_obs=np.log(0.5))` で計算せよ。
#
# **本文との対応**: 演習 11-2, 12-1, 12-4。
# %%
print("未来の極限: chi(a=e^5)/chi(今日) = %.2f" % ((float(bq.eta(5.0)) - float(bq.eta(rq.x_star()))) / chi1))
