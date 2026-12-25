# %% [markdown]
# # NB6 — パラメータ依存性の定量分析
#
# **対応する本文**: 第13章　/　**所要時間**: 1分（計算済みスペクトルを読む）
#
# **学習目標**
# 1. 各パラメータを動かしたとき、スペクトルのどこがどれだけ変わるかを数値で言えるようになる
# 2. その変化を、地平線・音地平線・減衰長・ポテンシャルの言葉で説明する
# 3. 縮退（$A_s$–$\tau$、曲率–$\Lambda$、$h$–$\sum m_\nu$）と、それが破れる場所を見つける
#
# 計算は2系統ある。`cmbcore`（本書のコード）と、レンズ・曲率が要るものは CLASS。
# どちらも `scripts/make_spectra.py` が書いた CSV を読むので、`classy` がなくても全図を再生できる。
# 動かさないものは $\Omega_bh^2=0.0224,\ \Omega_ch^2=0.120,\ h=0.674,\ n_s=0.965$, 質量ゼロの $\nu$ である。

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from cmbcore import Params, BackgroundCosmology, Recombination, analytic
from cmbcore import constants as const
from cmbcore.io import read_spectrum
from cmbcore.recombination import tau_instantaneous, z_reio_for_tau
from cmbcore.plotstyle import (use_style, save, label, ramp, COLORS, SOURCE_COLORS,
                               INK, MUTED, FAINT)

use_style()
try:
    import classy  # noqa: F401
    HAS_CLASSY = True
except ImportError:
    HAS_CLASSY = False
print("classy:", HAS_CLASSY, "（False でも CLASS の図は CSV から描く）")

base = read_spectrum("base150")          # 再電離なし
ell = base["ell"]
L = np.arange(2, 1501)


def fine(run, key="TT"):
    """D_l を全ての整数 l に補間する。"""
    return CubicSpline(run["ell"], run[key])(L)


def background(p):
    bg = BackgroundCosmology(p)
    return bg, Recombination(bg, p)


def pair(runs, ref, name, ratio_lim, xscale="linear", key="TT", xlim=(2, 1500), **kw):
    """上: D_l、下: 基準との比。runs = [(凡例, 配列, 色), ...]"""
    fig, (u, d) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.08})
    for text, D, c in runs:
        u.plot(L, D, color=c, lw=1.5, label=text)
        d.plot(L, D / ref, color=c, lw=1.5)
    d.axhline(1, color=INK, lw=0.7)
    d.set_ylim(*ratio_lim)
    d.set_xscale(xscale)
    d.set_xlim(*xlim)
    u.set_ylabel(rf"$\mathcal{{D}}_\ell^{{{key}}}\ [\mu\mathrm{{K}}^2]$")
    d.set_ylabel("ratio")
    d.set_xlabel(r"$\ell$")
    u.legend(**{"loc": "upper right", **kw})
    return fig, u, d


D0 = fine(base)


def features(D):
    """第1ピークの位置と高さ、高さの比 H2/H1・H3/H1、減衰尾 D(1400)/H1。"""
    return analytic.spectrum_features(L, D)


F0 = features(D0)
FEATURE_NAMES = analytic.FEATURES


def feature_table(rows):
    print(f"{'':24s}" + "".join(f"{n:>13s}" for n in FEATURE_NAMES))
    print(f"{'fiducial':24s}" + "".join(f"{v:13.4g}" for v in F0))
    for text, D in rows:
        print(f"{text:24s}" + "".join(f"{v:+12.1%} " for v in features(D) / F0 - 1))


# %% [markdown]
# ## 13.2 振幅と傾き $A_s,\ n_s$
#
# $C_\ell\propto A_s$ は厳密で、形は変わらない。$n_s$ は軸 $k_{\rm pivot}=0.05\ {\rm Mpc}^{-1}$
# （$\ell\simeq k\chi_*\simeq700$）のまわりにスペクトルを回す。

# %%
rb = read_spectrum("resp_base")
R0 = fine(rb)
runs = [(rf"$n_s={0.965 * (1 + 0.02 * j):.3f}$", fine(read_spectrum(f"resp_n_s_{j:+d}")), c)
        for j, c in zip((-2, -1, 1, 2), ramp(4))]
fig, u, d = pair(runs, R0, "ns", (0.8, 1.25), xscale="log", loc="upper left")
lk = 0.05 * 13890
d.plot(L, (L / lk) ** (0.965 * 0.04), ":", color=INK, lw=1.3, label=r"$(\ell/k_{\rm pivot}\chi_*)^{\Delta n_s}$")
d.legend(loc="upper right")
save("NB6_01_ns")
plt.show()

# %% [markdown]
# ## 13.3 バリオン密度 $\Omega_bh^2$（F6.1）

# %%
runs = [(r"$\Omega_bh^2=0.0200$", fine(read_spectrum("omegab_0.02")), COLORS[1]),
        (r"$\Omega_bh^2=0.0224$ (fiducial)", D0, INK),
        (r"$\Omega_bh^2=0.0250$", fine(read_spectrum("omegab_0.025")), COLORS[0])]
pair(runs, D0, "omegab", (0.8, 1.2))
save("NB6_02_omega_b")
plt.show()
feature_table([("0.0200 (-10.7%)", runs[0][1]),
               ("+10% (0.02464)", fine(read_spectrum("omegab_0.02464"))),
               ("0.0250 (+11.6%)", runs[2][1])])
for w in (0.0224, 0.02464):
    q = Params.physical(omega_b=w)
    bg, rec = background(q)
    print(f"omega_b={w}: R_s(z*)={float(rec._Rs(rec.x_star())):.3f}  z*={rec.z_star():.1f}  "
          f"r_s={float(rec.r_s(rec.x_star())) / const.Mpc:.2f} Mpc  "
          f"k_D={analytic.silk_scale(bg, rec) * const.Mpc:.4f} /Mpc")

# %% [markdown]
# **観測への含意** バリオンが増えると振動の中心がずれ、奇数番目（圧縮）の山が高く、偶数番目（膨張）の山が
# 低くなる。$H_2/H_1$ はほぼ $\Omega_bh^2$ だけで決まるので、CMB だけでバリオン密度が 1% 以下の精度で決まる。
# 音速が下がって $r_s$ が 1.2% 縮み、山はわずかに右へ動く。電子が増えて $k_D$ は 2.8% 大きくなるが、
# 高 $\ell$ では山の横ずれと奇偶の変化のほうが大きく、比の図に一様な持ち上がりとしては見えない。

# %% [markdown]
# ## 13.4 物質密度 $\Omega_ch^2$（F6.2）

# %%
cdm = {s: read_spectrum(f"omegac_{w}") for s, w in ((-1, "0.108"), (1, "0.132"))}
runs = [(r"$\Omega_ch^2=0.108$", fine(cdm[-1]), COLORS[1]),
        (r"$\Omega_ch^2=0.120$ (fiducial)", D0, INK),
        (r"$\Omega_ch^2=0.132$", fine(cdm[1]), COLORS[0])]
pair(runs, D0, "omegac", (0.75, 1.3))
save("NB6_03_omega_c")
plt.show()
feature_table([("-10%", runs[0][1]), ("+10%", runs[2][1])])

terms = read_spectrum("terms_fiducial")
fig, ax = plt.subplots()
for run, c, text in ((cdm[-1], COLORS[1], r"$\Omega_ch^2=0.108$"), (terms, INK, "0.120"),
                     (cdm[1], COLORS[0], "0.132")):
    ax.plot(L, fine(run, "isw_early"), color=c, label=text)
ax.set_xlim(2, 600)
ax.set_ylim(0, None)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell$ of the early ISW term alone $[\mu\mathrm{K}^2]$")
ax.legend()
save("NB6_04_early_isw")
plt.show()
for s in (-1, 1):
    e = fine(cdm[s], "isw_early").max() / fine(terms, "isw_early").max() - 1
    sw = fine(cdm[s], "sw").max() / fine(terms, "sw").max() - 1
    q = Params.physical(omega_c=0.120 * (1 + 0.1 * s))
    bg, rec = background(q)
    print(f"omega_c {10 * s:+d}%: z_eq={bg.z_eq():.0f}  早期ISWの最大値 {e:+.1%}  SW項の最大値 {sw:+.1%}  "
          f"r_s={float(rec.r_s(rec.x_star())) / const.Mpc:.1f}  "
          f"chi*={float(bg.comoving_distance(rec.x_star())) / const.Mpc:.0f} Mpc")

# %% [markdown]
# **観測への含意** CDM が増えると物質優勢が早く始まる。再結合の時点で放射が少ないぶん、ポテンシャルの減衰による
# 駆動も早期 ISW も弱まり、第1ピークが下がる（+10% で $-4.8\%$、早期 ISW 単独の電力は $-11.5\%$）。
# 第3ピークの高さはあまり変わらず、$H_3/H_1$ が 3.8% 上がる。$H_2/H_1$ はほとんど動かないので、
# $H_2/H_1$（バリオン）と $H_3/H_1$（物質）を合わせると2つの密度が分けて測れる。

# %% [markdown]
# ## 13.5 曲率と幾何縮退（F6.3, CLASS）
#
# $\Omega_bh^2,\Omega_ch^2$ と $100\theta_*$ を固定し、$\Omega_k$ を動かして $h$ で帳尻を合わせる。

# %%
A = read_spectrum("settingA_fiducial", "class")
C0 = fine(A)
runs = [("$\\Omega_k=0$", C0, INK)]
print("Omega_k     h      100theta*   Omega_Lambda   比-1 の最大(30<l<1500)   比-1 (l=2)")
for Ok, c in ((-0.05, COLORS[1]), (-0.02, COLORS[3]), (0.01, COLORS[0]), (0.02, COLORS[6])):
    r = read_spectrum(f"curv_{Ok:+g}", "class")
    D = fine(r)
    runs.append((rf"$\Omega_k={Ok:+g}$", D, c))
    m = L > 30
    print(f"{Ok:+.2f}   {r['meta']['h']:.3f}   {r['meta']['100*theta_star']:.4f}   "
          f"{r['meta'].get('Omega_Lambda', np.nan):8.3f}        {np.abs(D / C0 - 1)[m].max():.3%}"
          f"                {D[0] / C0[0] - 1:+.1%}")
pair(runs, C0, "curv", (0.85, 1.22), xscale="log", loc="upper left")
save("NB6_05_curvature")
plt.show()

# %% [markdown]
# **観測への含意** $h$ が 0.52 から 0.81 まで動いても、$\ell>30$ のスペクトルの違いは 1% 程度しかない。CMB の一次異方性は
# 「どの角度に見えるか」しか知らないからである。違いは後期 ISW の効く $\ell\lesssim30$ に出るが、cosmic variance に埋もれる。
# 縮退を破るのはレンズ効果、BAO、$H_0$ の直接測定である。

# %% [markdown]
# ## 13.6 光学的厚み $\tau$（F6.4）

# %%
taus = (0.02, 0.054, 0.10, 0.15)
tau_runs = {t: read_spectrum(f"tau_{t:g}") for t in taus}
colors = ramp(4)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
print("tau     l=500 の比    exp(-2 tau)   相対差")
for t, c in zip(taus, colors):
    r = fine(tau_runs[t]) / D0
    axes[0].semilogx(L, r, color=c, label=rf"$\tau={t:g}$")
    axes[1].semilogx(L, r * np.exp(2 * t), color=c)
    axes[0].axhline(np.exp(-2 * t), color=c, ls=":", lw=1)
    q = r[500 - 2]
    print(f"{t:5.3f}   {q:.4f}       {np.exp(-2 * t):.4f}      {q / np.exp(-2 * t) - 1:+.2%}")
    assert abs(q / np.exp(-2 * t) - 1) < 0.01
axes[0].set_title(r"$A_s$ fixed (dotted: $e^{-2\tau}$)", loc="left")
axes[1].set_title(r"$A_s e^{-2\tau}$ fixed", loc="left")
axes[0].set_ylabel(r"$\mathcal{D}_\ell/\mathcal{D}_\ell(\tau=0)$")
axes[1].set_ylabel(r"$e^{2\tau}\,\mathcal{D}_\ell/\mathcal{D}_\ell(\tau=0)$")
axes[0].legend(loc="upper right")
axes[0].set_ylim(0.7, 1.12)
for ax in axes:
    ax.set_xlim(2, 1500)
    ax.set_xlabel(r"$\ell$")
fig.tight_layout()
save("NB6_06_tau")
plt.show()

# %% [markdown]
# **観測への含意** 温度だけでは $A_se^{-2\tau}$ の積しか測れない。$\ell\lesssim20$ のわずかな違いは cosmic variance より小さい。
# 縮退を破るのは偏光で、再電離で散乱した光が低 $\ell$ の EE にバンプを作る。

# %%
fig, ax = plt.subplots()
amps = []
for t, c in zip(taus, colors):
    EE = fine(tau_runs[t], "EE")
    ax.loglog(L, EE, color=c, label=rf"$\tau={t:g}$")
    m = L < 20
    amps.append(EE[m].max())
    ax.plot(L[m][EE[m].argmax()], amps[-1], "o", color=c, ms=5)
ax.loglog(L, fine(base, "EE"), color=MUTED, lw=1.2, ls="--", label="no reionization")
ax.set_xlim(2, 1500)
ax.set_ylim(1e-6, 100)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell^{EE}\ [\mu\mathrm{K}^2]$")
ax.legend(loc="lower right")
save("NB6_07_ee_bump")
plt.show()
slope = np.polyfit(np.log(taus), np.log(amps), 1)[0]
print("バンプの高さ:", ", ".join(f"tau={t:g}: {a:.2e}" for t, a in zip(taus, amps)))
print(f"cmbcore: 高さ ∝ tau^{slope:.2f}")
z_c, amp_c, tau_c, pos_c = (6, 8, 10, 15), [], [], []
for z in z_c:
    r = read_spectrum(f"zre_{z}", "class")
    m = r["ell"] < 25
    amp_c.append(r["EE"][m].max())
    pos_c.append(r["ell"][m][r["EE"][m].argmax()])
    tau_c.append(r["meta"]["tau_reio"])
print(f"CLASS  : 高さ ∝ tau^{np.polyfit(np.log(tau_c), np.log(amp_c), 1)[0]:.2f},  "
      f"位置 l = {[int(v) for v in pos_c]} (z_re = {z_c})")

# %% [markdown]
# **何を読み取るか** 散乱される割合が $\tau$、振幅も $\tau$ に比例するので、電力は $\tau^2$ が目安になる。
# 数値の指数は 1.6〜1.8 で、2 より小さい。電子の見る四重極は $z=2$〜20 でほとんど同じなので、原因は四重極の大きさではない。
# $\tau$ を上げると散乱の期間が延び、違う時刻に見える別々の四重極が一部打ち消し合うためである（本文 13.6）。

# %% [markdown]
# ## 13.6 再電離の時期 $z_{\rm re}$（F6.5）

# %%
q = Params.fiducial()
runs = []
print("z_re   tau(式 S13.3)   tau(数値積分)   差      CLASS (ヘリウム込みの細部が異なる)")
for z, c, tc in zip(z_c, colors, tau_c):
    pr = Params.physical(tau_reio=1.0, z_reio=float(z))
    _, rec = background(pr)
    t_num, t_form = rec.tau_reionization(), float(tau_instantaneous(q, z))
    print(f"{z:4d}     {t_form:.4f}         {t_num:.4f}      {t_num / t_form - 1:+.2%}    {tc:.4f}")
    runs.append((rf"$z_{{\rm re}}={z}$", fine(read_spectrum(f"zre_{z}")), c))
pair(runs, D0, "zre", (0.65, 1.05), xscale="log", loc="upper left")
save("NB6_08_zre")
plt.show()
print(f"tau = 0.054 になる z_re: {z_reio_for_tau(0.054):.2f} （水素のみ、Y_p = 0）")

# %% [markdown]
# ## 13.7 再結合の時期 $z_*$（F6.6）
#
# Peebles 方程式の温度の引数を ±5% ずらして $z_*$ を動かす。山の位置は $\ell_A=\pi\chi_*/r_s$ に比例するので
#
# $$\frac{\partial\ln\ell_1}{\partial\ln(1+z_*)}\simeq
#   \frac{c}{\mathcal H_*\chi_*}+\frac{c_s(z_*)}{\mathcal H_*r_s(z_*)}$$

# %%
q = Params.fiducial()
bg, rec = background(q)
xs = rec.x_star()
Hs = float(bg.Hp(xs))
rs, chi = float(rec.r_s(xs)), float(bg.comoving_distance(xs))
cs = const.c / np.sqrt(3 * (1 + float(rec._Rs(xs))))
terms_ = (const.c / (Hs * chi), cs / (Hs * rs))
pred = sum(terms_) * rec.z_star() / (1 + rec.z_star())
print(f"解析: {terms_[0]:.3f} (距離) + {terms_[1]:.3f} (音地平線) -> d ln l_1/d ln z* = {pred:.3f}")
lo, hi = (read_spectrum(f"recomb_{s}") for s in ("+0.05", "-0.05"))
info = {}
for s, r in (("+0.05", lo), ("-0.05", hi)):
    b2, r2 = background(Params.physical(recomb_shift=float(s)))
    info[s] = (r2.z_star(), analytic.acoustic_scale(b2, r2), analytic.spectrum_peaks(L, fine(r))[0][:3],
               analytic.visibility_width(r2), analytic.silk_scale(b2, r2) * const.Mpc,
               float(r2.r_s(r2.x_star())) / const.Mpc)
    print(f"z*={info[s][0]:.1f}  l_A={info[s][1]:.1f}  peaks={info[s][2]}  sigma_z={info[s][3]:.1f}  "
          f"k_D={info[s][4]:.4f}  r_s={info[s][5]:.1f} Mpc")
dlnz = np.log(info["-0.05"][0] / info["+0.05"][0])
num = np.log(info["-0.05"][2] / info["+0.05"][2]) / dlnz
print(f"数値: l_1: {num[0]:.3f}  l_2: {num[1]:.3f}  l_3: {num[2]:.3f}   予想との差 {num[0] / pred - 1:+.1%}")
assert abs(num[0] / pred - 1) < 0.10
runs = [(rf"$z_*={info['+0.05'][0]:.0f}$", fine(lo), COLORS[1]), (rf"$z_*={rec.z_star():.0f}$", D0, INK),
        (rf"$z_*={info['-0.05'][0]:.0f}$", fine(hi), COLORS[0])]
pair(runs, D0, "recomb", (0.7, 1.35))
save("NB6_09_recombination_shift")
plt.show()
feature_table([(f"z*={info['+0.05'][0]:.0f} ({info['+0.05'][0] / rec.z_star() - 1:+.1%})", fine(lo)),
               (f"z*={info['-0.05'][0]:.0f} ({info['-0.05'][0] / rec.z_star() - 1:+.1%})", fine(hi))])

# %% [markdown]
# **観測への含意** 再結合を早めると、音波が走る時間が減って $r_s$ が縮み、山は右へ動く。効果の 9 割以上が $r_s$ から来る。
# 微細構造定数の変化や再結合期のエネルギー注入は、この動きと減衰尾の変化として制限される。

# %% [markdown]
# ## 13.8 ニュートリノ質量 $\sum m_\nu$（F6.7）
#
# CLASS で縮退した3種を仮定する。$h$ 固定と $\theta_*$ 固定の2通り、レンズなし・ありの両方を見る。

# %%
masses = (0.06, 0.12, 0.3, 0.6)
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey="col")
nu0 = {k: fine(read_spectrum(f"mnu_0_h_{k}", "class")) for k in ("unlensed", "lensed")}
print("最大変化 |比-1|          l<30     30<l<300   l>300")
for row, fixed in zip(axes, ("h", "theta")):
    for ax, lens in zip(row, ("unlensed", "lensed")):
        for m, c in zip(masses, colors):
            r = fine(read_spectrum(f"mnu_{m:g}_{fixed}_{lens}", "class")) / nu0[lens] - 1
            ax.plot(L, 100 * r, color=c, label=rf"$\sum m_\nu={m:g}$ eV")
            a_ = np.abs(r)
            print(f"{fixed:5s} {lens:8s} {m:5g} eV   {a_[L < 30].max():7.2%}  "
                  f"{a_[(L > 30) & (L < 300)].max():7.2%}   {a_[L > 300].max():7.2%}")
            if fixed == "theta" and lens == "unlensed" and m == 0.3:
                assert a_[L > 30].max() < 0.05
        ax.set_xscale("log")
        ax.set_xlim(2, 1500)
        name = r"$\theta_*$" if fixed == "theta" else "$h$"
        ax.set_title(f"{name} fixed, {lens}", loc="left")
    row[0].set_ylabel(r"$\Delta\mathcal{D}_\ell/\mathcal{D}_\ell$ [%]")
for ax in axes[1]:
    ax.set_xlabel(r"$\ell$")
axes[0, 0].legend(loc="lower left", fontsize=9)
fig.tight_layout()
save("NB6_10_mnu")
plt.show()

# %% [markdown]
# **観測への含意** $h$ を固定すると、変化のほとんどは距離 $\chi_*$ が縮んで山が横にずれる効果である。$\theta_*$ を合わせ直すと
# 差は小さくなる。CMB の一次異方性だけでは質量に鈍い。

# %% [markdown]
# ### レンズによる平滑化と $P(k)$ の抑制

# %%
fig, (u, d) = plt.subplots(1, 2, figsize=(9.4, 4.1))
print("sum m_nu   f_nu     P(k=1/Mpc)比-1 [Omega_m h^2 固定]  [Omega_c h^2 固定]   -8 f_nu")
for m, c in zip((0.0,) + masses, ("k",) + tuple(colors)):
    tag = "h" if m == 0 else "theta"
    l_ = fine(read_spectrum(f"mnu_{m:g}_{tag}_lensed", "class"))
    n_ = fine(read_spectrum(f"mnu_{m:g}_{tag}_unlensed", "class"))
    u.plot(L, 100 * (l_ / n_ - 1), color=c, lw=1.4, label=rf"$\sum m_\nu={m:g}$ eV")
    if m == 0:
        P0 = read_spectrum("mnu_0_h_unlensed_pk", "class")
        continue
    P, Pc = (read_spectrum(f"mnu_{m:g}_{s}_unlensed_pk", "class") for s in ("om", "h"))
    ratio = P["P_Mpc3"] / np.interp(P["k_invMpc"], P0["k_invMpc"], P0["P_Mpc3"])
    fnu = m / 93.14 / (0.0224 + 0.120)
    d.semilogx(P["k_invMpc"], 100 * (ratio - 1), color=c)
    d.axhline(-800 * fnu, color=c, ls=":", lw=1)
    print(f"{m:6g}   {fnu:.4f}     {ratio[-1] - 1:+.3f}  ({(ratio[-1] - 1) / fnu:.1f} f_nu)"
          f"              {Pc['P_Mpc3'][-1] / P0['P_Mpc3'][-1] - 1:+.3f}              {-8 * fnu:+.3f}")
u.set_xlim(2, 1500)
u.set_xlabel(r"$\ell$")
u.set_ylabel("lensed / unlensed $-1$ [%]")
u.legend(loc="upper left", fontsize=9)
d.set_xlim(1e-3, 1)
d.set_xlabel(r"$k\ [\mathrm{Mpc}^{-1}]$")
d.set_ylabel(r"$\Delta P/P$ [%]   (dotted: $-8f_\nu$)")
fig.tight_layout()
save("NB6_11_mnu_lensing_pk")
plt.show()

# %% [markdown]
# **何を読み取るか** 質量が増えると、自由流のため小スケールの構造が育たず $P(k)$ が下がり、レンズ平滑化も弱まる
# （左図の波の振幅が小さくなる）。$-8f_\nu$ は $\Omega_mh^2$ を固定し $f_\nu$ が小さいときの漸近値で、
# $\Omega_ch^2$ を固定すると物質の総量が増えるぶん、抑制は小さく見える。固定するものを書かない「%」は意味を持たない。

# %% [markdown]
# ### `cmbcore` の質量ニュートリノ
#
# `cmbcore` は運動量 $q$ ごとに多重極の階層を解く（本文 13.8）。CLASS と同じ設定（質量は1種、$h$ 固定）で比べる。

# %%
fig, ax = plt.subplots()
print("sum m_nu   cmbcore と CLASS の比の差（最大）   効果の大きさ（最大）")
for m, c in zip(masses, colors):
    mine = read_spectrum(f"mnu_{m:g}")["TT"] / base["TT"]
    ref = CubicSpline(L, fine(read_spectrum(f"mnu1_{m:g}", "class")) / C0)(ell)
    ax.plot(L, 100 * (CubicSpline(ell, mine)(L) - 1), color=c, label=rf"$\sum m_\nu={m:g}$ eV")
    ax.plot(ell[::2], 100 * (ref[::2] - 1), "o", color=c, ms=3)
    print(f"{m:6g}         {np.abs(mine - ref).max():.2e}                     {np.abs(ref - 1).max():.3f}")
    assert np.abs(mine - ref).max() < 2e-3
ax.plot([], [], "o", color=MUTED, ms=3, label="CLASS")
ax.set_xscale("log")
ax.set_xlim(2, 1500)
ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\Delta\mathcal{D}_\ell/\mathcal{D}_\ell$ [%]")
ax.legend(loc="lower left")
save("NB6_12_mnu_cmbcore")
plt.show()

# %% [markdown]
# ## 13.9 応答行列（F6.8）
#
# $\partial\ln\mathcal D_\ell/\partial\ln p$ を5点ステンシルで求める。基準は $\tau=0.054$。

# %%
def response(par, step):
    f = {j: np.log(fine(read_spectrum(f"resp_{par}_{j:+d}"))) for j in (-2, -1, 1, 2)}
    five = (f[-2] - 8 * f[-1] + 8 * f[1] - f[2]) / (12 * step)
    three = (f[1] - f[-1]) / (2 * step)
    return five, np.abs(five - three).max()


PARS = [("omega_b", r"$\Omega_bh^2$", 0.02), ("omega_c", r"$\Omega_ch^2$", 0.02), ("h", "$h$", 0.02),
        ("tau", r"$\tau$", 0.05), ("n_s", "$n_s$", 0.02)]
M = [np.ones(len(L))]
for par, _, step in PARS:
    r, err = response(par, step)
    M.append(r)
    print(f"{par:8s} 3点と5点の差の最大 {err:.3f}  (応答の最大 {np.abs(r).max():.2f})")
M = np.array(M)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.pcolormesh(L, np.arange(len(M) + 1), M[:, :-1], cmap="RdBu_r", vmin=-2, vmax=2,
                   shading="flat", rasterized=True)
ax.set_yticks(np.arange(len(M)) + 0.5, ["$A_s$"] + [t for _, t, _ in PARS])
ax.invert_yaxis()
ax.grid(False)
ax.set_xlabel(r"$\ell$   (triangles: peaks)")
for lp in analytic.spectrum_peaks(L, R0)[0][:4]:
    ax.plot(lp, 0, "v", color=INK, ms=6, clip_on=False)
fig.colorbar(im, ax=ax, label=r"$\partial\ln\mathcal{D}_\ell/\partial\ln p$", extend="both")
save("NB6_13_response")
plt.show()

print("\n特徴量の応答 d ln X / d ln p")
print(f"{'':10s}" + "".join(f"{n:>13s}" for n in FEATURE_NAMES))
for par, _, step in PARS:
    f = {j: np.log(features(fine(read_spectrum(f"resp_{par}_{j:+d}")))) for j in (-2, 2)}
    print(f"{par:10s}" + "".join(f"{v:13.2f}" for v in (f[2] - f[-2]) / (4 * step)))

# %% [markdown]
# **何を読み取るか** 縦縞（$\ell$ ごとに符号が変わる）は山の横ずれ、一様な色は振幅の変化を表す。
# $\tau$ の行は $\ell>30$ で一様に $-2\tau=-0.108$ となり、$A_s$ の行と区別がつかない。
# $h$ と $\Omega_ch^2$ の縞は同じ位置に並ぶ。どちらも山を横に動かすからで、片方の変化をもう片方で
# 打ち消せる。これが、平坦な宇宙で CMB が $h$ と $\Omega_m$ を単独では決めにくい理由である。
#
# ## 【課題】
# 1. 応答行列から、$\ell_1$ を動かさない $(\Omega_ch^2,h)$ の組み合わせを求め、文献の縮退方向 $\Omega_mh^3=$一定（$\Omega_mh^2\propto h^{-1}$）と比べよ。
# 2. $\Omega_bh^2$ を +10% したとき、$A_s$ と $n_s$ を調整してどこまで元に戻せるか、応答行列で最小二乗せよ。
# 3. 同じ $\tau$ を、一瞬の散乱と、$z_{\rm re}$ から今日まで続く散乱に分けたとき、EE のバンプの高さを比べよ。
#
# **本文との対応**: 演習 13-1〜13-3。
