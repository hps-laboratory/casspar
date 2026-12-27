"""計算途中の結果を確認する (読み取りだけなので, 計算中に実行してよい).

使い方: 別のターミナルで casspar-v1.3 フォルダに移動し, python3 check_results.py
"""
import json
import math
from pathlib import Path

# Linux で計算したシード 0 の共通係数版の [A の相対誤差, beta の MAE] (説明変数が空間依存の 36 条件)
REF = {
    "point|9|400": [0.03145, 0.003586],
    "column|9|400": [0.004062, 0.001434],
    "queen|9|400": [0.167465, 0.028705],
    "hub|9|400": [0.256926, 0.005892],
    "point|9|1000": [0.011322, 0.01451],
    "column|9|1000": [0.004597, 0.014098],
    "queen|9|1000": [0.084504, 0.018697],
    "hub|9|1000": [0.060456, 0.014901],
    "point|9|2000": [0.009672, 0.00476],
    "column|9|2000": [0.002769, 0.002894],
    "queen|9|2000": [0.045815, 0.015473],
    "hub|9|2000": [0.025319, 0.005464],
    "point|25|400": [0.020718, 0.01352],
    "column|25|400": [0.007006, 0.01457],
    "queen|25|400": [0.211369, 0.030052],
    "hub|25|400": [0.239006, 0.020363],
    "point|25|1000": [0.012771, 0.007504],
    "column|25|1000": [0.003886, 0.007246],
    "queen|25|1000": [0.121415, 0.007565],
    "hub|25|1000": [0.03864, 0.005806],
    "point|25|2000": [0.006989, 0.003836],
    "column|25|2000": [0.002492, 0.003528],
    "queen|25|2000": [0.075373, 0.009746],
    "hub|25|2000": [0.036241, 0.00417],
    "point|49|400": [0.017661, 0.013272],
    "column|49|400": [0.006152, 0.005909],
    "queen|49|400": [0.170132, 0.01613],
    "hub|49|400": [0.189449, 0.005616],
    "point|49|1000": [0.012214, 0.006784],
    "column|49|1000": [0.00341, 0.004335],
    "queen|49|1000": [0.120829, 0.011579],
    "hub|49|1000": [0.03413, 0.004379],
    "point|49|2000": [0.008881, 0.004493],
    "column|49|2000": [0.002561, 0.004883],
    "queen|49|2000": [0.088157, 0.007874],
    "hub|49|2000": [0.022066, 0.004289],
}
PLANNED = {"revision": 72, "large_t": 8}  # 条件の数

here = Path(__file__).resolve().parent
bad = far = n_cmp = total = 0
for grid, n_cond in PLANNED.items():
    path = here / "experiments" / "results" / f"v1_3_{grid}" / "results.jsonl"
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
if bad or far:
    print("要確認: この表示をそのまま送ってください")
elif not n_cmp:
    print("比較できる結果がまだありません. しばらくしてからもう一度実行してください")
else:
    print("OK")
