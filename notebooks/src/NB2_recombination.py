# %% [markdown]
# # NB2 — 再結合と最終散乱面
#
# **対応する本文**: 第3章　/　**所要時間**: 3分
#
# **学習目標**
# 1. Saha 平衡がいつ、なぜ破れるかを Peebles 解との比較で見る
# 2. $\tau(x)$ と可視度関数 $\tilde g(x)$ から「最終散乱面」の位置と厚みを測る
# 3. 残留電離度の $\Omega_b$ 依存と、再電離が作る $\tilde g$ の第2の山を確認する

# %%
import numpy as np
import matplotlib.pyplot as plt
from cmbcore import Params, BackgroundCosmology, Recombination, analytic
from cmbcore import constants as const
from cmbcore.plotstyle import use_style, save, label, ramp, COLORS, INK, MUTED, FAINT

use_style()
p = Params.fiducial()
bg = BackgroundCosmology(p)
rec = Recombination(bg, p)
xs = rec.x_star()
print(f"x_* = {xs:.4f}, z_* = {rec.z_star():.1f}, "
      f"r_s(z_*) = {float(rec.r_s(xs)) / const.Mpc:.2f} Mpc")

# %% [markdown]
# ## F2.1 自由電子の割合 $X_e$
#
# 束縛エネルギー 13.6 eV に対し、再結合は $k_BT\simeq0.26$ eV まで遅れる。光子がバリオンの
# $10^9$ 倍あり、プランク分布の裾だけで水素を電離し続けられるからである。

# %%
x = np.linspace(-7.8, -4.5, 1500)
z = np.exp(-x) - 1
fig, ax = plt.subplots()
ax.semilogy(z, rec.Xe(x), color=COLORS[0], label="Saha, then Peebles")
ax.semilogy(z, rec._saha_Xe(x), "--", color=COLORS[1], label="Saha equilibrium only")
ax.axvline(rec.z_star(), color=MUTED, lw=0.9)
label(ax, rec.z_star() + 15, 1.6e-4, rf"$z_*={rec.z_star():.0f}$", ha="right")
ax.set_xlim(1800, 200)
ax.set_ylim(1e-4, 2)
ax.set_xlabel("redshift $z$")
ax.set_ylabel(r"$X_e$")
ax.legend(loc="upper right")
save("NB2_01_xe")
plt.show()
for level in (0.9, 0.5, 0.1):
    zp = np.interp(-level, -rec.Xe(x), z)
    zs = np.interp(-level, -rec._saha_Xe(x), z)
    print(f"X_e = {level}: Peebles z = {zp:.0f},  Saha z = {zs:.0f},  kT = "
          f"{const.k_B * p.T_CMB * (1 + zp) / const.eV:.3f} eV")
print(f"残留電離度 X_e(z=0) = {float(rec.Xe(0.0)):.2e}")

# %% [markdown]
# **読み取り問い** $X_e\simeq0.5$ 以降で Peebles 解が Saha 解より大きいのはなぜか？
#
# <details><summary>答え</summary>
# 基底状態への直接再結合は、出た光子がすぐ別の原子を電離するので正味ゼロ。Ly$\alpha$ 光子も
# 共鳴散乱で閉じ込められるため、$n=2$ から基底へ落ちる速さ（2光子崩壊と Ly$\alpha$ の
# 赤方偏移脱出）が律速になり、平衡値に追いつけない。
# </details>

# %% [markdown]
# ## F2.2 光学的厚みとその微分

# %%
x = np.linspace(-11.5, 0, 3000)
fig, ax = plt.subplots()
ax.semilogy(x, rec.tau(x), label=r"$\tau$")
ax.semilogy(x, np.abs(rec.dtau(x)), label=r"$|\tau^\prime|$")
ax.semilogy(x, np.abs(rec.ddtau(x)), label=r"$|\tau^{\prime\prime}|$", lw=1.2)
ax.axhline(1, color=INK, lw=0.8)
ax.axvline(xs, color=MUTED, lw=0.9)
label(ax, xs + 0.1, 3e4, r"$\tau(x_*)=1$")
ax.set_ylim(1e-8, 1e5)
ax.set_xlabel(r"$x=\ln a$")
ax.legend(loc="lower left")
save("NB2_02_tau")
plt.show()

# %% [markdown]
# ## F2.3 可視度関数
#
# $\tilde g=-\tau'e^{-\tau}$ は「今見える光子が最後に散乱された時刻」の確率密度なので、積分は 1 になる。

# %%
g = rec.g_tilde(x)
print(f"int g dx = {rec.visibility_norm():.8f}")
xz = np.linspace(-7.5, -6.4, 4000)
gz = rec.g_tilde(xz)
half = xz[gz > gz.max() / 2]
z1, z2 = np.exp(-half[0]) - 1, np.exp(-half[-1]) - 1
print(f"peak z = {np.exp(-xz[gz.argmax()]) - 1:.0f},  FWHM: z = {z2:.0f}..{z1:.0f} "
      f"(幅 {z1 - z2:.0f}),  ガウス換算の標準偏差 Delta z = {analytic.visibility_width(rec):.0f}")
fig, (l, r) = plt.subplots(1, 2, figsize=(10, 4))
l.plot(x, g)
l.set_xlabel(r"$x=\ln a$")
l.set_ylabel(r"$\tilde g(x)$")
r.plot(np.exp(-xz) - 1, gz)
r.axvspan(z2, z1, color=FAINT, alpha=0.6, lw=0)
r.axvline(rec.z_star(), color=MUTED, lw=0.9)
label(r, (z1 + z2) / 2, 0.35, f"FWHM = {z1 - z2:.0f}\n" + r"($\sigma_z$ = %.0f)"
      % analytic.visibility_width(rec), ha="center")
label(r, rec.z_star() - 12, 5.05, r"$z_*$")
r.set_xlim(1600, 700)
r.set_ylim(0, 5.4)
r.set_xlabel("redshift $z$")
fig.tight_layout()
save("NB2_03_visibility")
plt.show()

# %% [markdown]
# **読み取り問い** よく引かれる「最終散乱面の厚み $\Delta z\simeq80$」は図のどの長さか？
#
# <details><summary>答え</summary>
# ガウス関数とみなしたときの標準偏差で、半値全幅（約 190）の $1/2.355$ にあたる。
# どちらの定義かで 2.4 倍違うので、数値を引用するときは必ず定義を添える。
# </details>

# %% [markdown]
# ## F2.4 光子の平均自由行程
#
# $\lambda_{\rm mfp}/(c/H)=H/(n_e\sigma_Tc)=1/|\tau'|$。1 を超えると光子は地平線内で散乱されない。

# %%
fig, ax = plt.subplots()
ax.semilogy(x, 1 / np.abs(rec.dtau(x)))
ax.axhline(1, color=INK, lw=0.8)
ax.axvline(xs, color=MUTED, lw=0.9)
label(ax, xs + 0.12, 2e-4, r"$x_*$")
label(ax, -11.3, 1.7, "one Hubble length")
ax.set_xlabel(r"$x=\ln a$")
ax.set_ylabel(r"$\lambda_{\rm mfp}\,/\,(c/H)$")
save("NB2_04_mfp")
plt.show()

# %% [markdown]
# ## 追加実験 (a) 残留電離度とバリオン量
#
# 凍結は再結合率 $n_e\alpha^{(2)}$ が $H$ を下回ったときに起きるので、
# $X_e^{\rm res}\propto\sqrt{\Omega_m}/\Omega_bh$ が期待される。

# %%
wb = np.array([0.010, 0.0224, 0.035])
fig, ax = plt.subplots()
xx = np.linspace(-7.6, 0, 1200)
res = []
for w, c in zip(wb, ramp(3)):
    q = Params.physical(omega_b=w, omega_c=0.1424 - w)          # Omega_m h^2 は固定
    r_ = Recombination(BackgroundCosmology(q), q)
    res.append(float(r_.Xe(0.0)))
    ax.loglog(np.exp(-xx), r_.Xe(xx), color=c, label=rf"$\Omega_bh^2={w:g}$")
ax.set_xlim(2000, 1)
ax.set_xlabel("$1+z$")
ax.set_ylabel(r"$X_e$")
ax.legend(loc="lower left")
save("NB2_05_freezeout")
plt.show()
slope = np.polyfit(np.log(wb), np.log(res), 1)[0]
print("X_e(res) =", ["%.2e" % r_ for r_ in res], f"-> べき指数 {slope:.2f}（予想 -1）")

# %% [markdown]
# ## 追加実験 (b) 再電離と $\tilde g$ の第2の山（第13章の伏線）

# %%
q = Params(tau_reio=1.0, z_reio=8.0)
rr = Recombination(BackgroundCosmology(q), q)
xx = np.linspace(-8, 0, 3000)
fig, ax = plt.subplots()
ax.semilogy(xx, rr.g_tilde(xx), label=r"reionization at $z_{\rm re}=8$")
ax.semilogy(xx, rec.g_tilde(xx), "--", label="no reionization")
ax.set_ylim(1e-5, 10)
ax.set_xlabel(r"$x=\ln a$")
ax.set_ylabel(r"$\tilde g(x)$")
ax.legend()
save("NB2_06_reionization")
plt.show()
late = xx > -np.log(31)
print(f"tau_re = {rr.tau_reionization():.4f},  第2の山の面積 = "
      f"{np.trapezoid(rr.g_tilde(xx[late]), xx[late]):.4f} (= 1 - e^-tau = "
      f"{1 - np.exp(-rr.tau_reionization()):.4f})")

# %% [markdown]
# **検収値**: $z_*=1090\pm10$、$X_e$ の凍結値 $\sim2\times10^{-4}$、$\int\tilde g\,dx=1$、
# $\Delta z=80\pm15$（標準偏差）。

# %%
assert abs(rec.z_star() - 1090) < 10
assert 1e-4 < float(rec.Xe(0.0)) < 4e-4
assert abs(rec.visibility_norm() - 1) < 1e-4
assert abs(analytic.visibility_width(rec) - 80) < 15
print("検収値: すべて合格")

# %% [markdown]
# ## 【課題】
# 1. $\Lambda_{2s\to1s}=0$（2光子崩壊なし）にすると再結合は早まるか遅れるか。
#    `const.Lambda_2s1s` を書き換えて確かめ、値を元に戻せ。
# 2. `Params(recomb_shift=0.05)` で $z_*$ がどれだけ動くか予想してから計算せよ。
# 3. 残留電離度の $\Omega_mh^2$ 依存（予想 $\propto\sqrt{\Omega_mh^2}$）を同じ方法で調べよ。
#
# **本文との対応**: 演習 3-1〜3-3。
