"""計算途中の結果を確認する (読み取りだけなので, 計算中に実行してよい).

使い方: 別のターミナルで casspar-v1.4.2 フォルダに移動し, python3 check_results.py
"""
import json
import math
from pathlib import Path

# Linux で計算したシード 0 の共通係数版の [A の相対誤差, beta の MAE] (説明変数が空間依存の 36 条件)
REF = {
    "point|9|400": [0.031155, 0.001434],
    "point|9|1000": [0.011629, 0.013922],
    "point|9|2000": [0.009669, 0.005175],
    "point|25|400": [0.020929, 0.011901],
    "point|25|1000": [0.012734, 0.007102],
    "point|25|2000": [0.006981, 0.003536],
    "point|49|400": [0.017607, 0.012492],
    "point|49|1000": [0.012246, 0.006971],
    "column|9|400": [0.004004, 0.001125],
    "column|9|1000": [0.004713, 0.013856],
    "column|9|2000": [0.002736, 0.003032],
    "column|25|400": [0.006971, 0.01414],
    "point|49|2000": [0.00888, 0.004365],
    "column|25|1000": [0.003883, 0.007119],
    "column|49|400": [0.006194, 0.006239],
    "column|25|2000": [0.002483, 0.003451],
    "column|49|1000": [0.003391, 0.004406],
    "queen|9|400": [0.168379, 0.033355],
    "queen|9|1000": [0.086019, 0.017354],
    "column|49|2000": [0.002571, 0.004822],
    "queen|9|2000": [0.046601, 0.016605],
    "queen|25|400": [0.211661, 0.025286],
    "queen|25|1000": [0.122226, 0.006068],
    "queen|25|2000": [0.075331, 0.008498],
    "queen|49|400": [0.170543, 0.012144],
    "queen|49|1000": [0.12121, 0.008538],
    "hub|9|400": [0.067373, 0.003807],
    "hub|9|1000": [0.060158, 0.014765],
    "hub|9|2000": [0.024866, 0.005579],
    "hub|25|400": [0.152395, 0.020583],
    "hub|25|1000": [0.038181, 0.005768],
    "queen|49|2000": [0.0888, 0.006954],
    "hub|25|2000": [0.036104, 0.003421],
    "hub|49|400": [0.134215, 0.005856],
    "hub|49|1000": [0.033875, 0.0046],
    "hub|49|2000": [0.02022, 0.004366],
}
PLANNED = {"revision": 72, "large_t": 8}  # 条件の数

here = Path(__file__).resolve().parent
bad = far = n_cmp = total = 0
path = here / "experiments" / "results" / "v1_4_2_small_sample" / "results.jsonl"
if path.exists():
    rows = [ln for ln in path.read_text().splitlines() if ln.endswith("}")]
    err = sum('"status": "error"' in ln for ln in rows)
    print(f"small_sample: {len(rows)} 件完了 (200 反復なら全 4800 件), エラー {err} 件")
    bad += err
    total += len(rows)
for grid, n_cond in PLANNED.items():
    path = here / "experiments" / "results" / f"v1_4_2_{grid}" / "results.jsonl"
    if not path.exists():
        print(f"{grid}: まだ結果がありません")
        continue
    n = common = 0
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # 書き込み中の行
            continue
        n += 1
        v = [r.get(f"{k}_{m}") for m in ("CASSPAR", "CASSPAR-common", "CASSPAR-local") for k in ("A_relerr", "beta_MAE")]
        if r.get("status") != "ok" or any(x is None or not math.isfinite(x) for x in v):
            bad += 1
            print("  異常:", r.get("run_id"), r.get("status"), v)
            continue
        if r["rho_hat_CASSPAR"] >= 1:
            bad += 1
            print("  異常 (rho >= 1):", r["run_id"])
        common += r["effects_CASSPAR"] == "common"
        ref = REF.get(f"{r['W_type']}|{r['P']}|{r['T']}")
        if grid == "revision" and r["seed"] == 0 and r["x_spatial"] == 1.5 and ref:
            n_cmp += 1
            if any(abs(a - b) > max(0.01, 0.05 * abs(b)) for a, b in zip(v[2:4], ref)):
                far += 1
                print("  Linux と差あり:", r["run_id"], "Mac", [round(x, 4) for x in v[2:4]], "Linux", ref)
    total += n
    print(f"{grid}: {n} 件完了 (200 反復なら全 {200 * n_cond} 件), 共通係数を選んだ割合 {100 * common / max(n, 1):.1f}%")
print(f"エラー・非有限値: {bad} 件 / {total} 件")
print(f"Linux との比較 (シード 0): {n_cmp} 件中, 差が大きいもの {far} 件")
if bad or far > 2:
    print("要確認: この表示をそのまま送ってください")
elif far:
    print("OK (差があるのは, ほぼ同点の候補の選び方が Mac と Linux で分かれたもので, 2 件までは正常です)")
elif not n_cmp:
    print("ここまでエラーはありません (Linux と比較できるのは, 論文の数値例の計算が始まってからです)")
else:
    print("OK")
