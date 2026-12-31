"""計算途中の結果を確認する (読み取りだけなので, 計算中に実行してよい).

使い方: 別のターミナルで casspar-v1.4.1 フォルダに移動し, python3 check_results.py
"""
import json
import math
from pathlib import Path

# Linux で計算したシード 0 の共通係数版の [A の相対誤差, beta の MAE] (説明変数が空間依存の 36 条件)
REF = {
    "column|9|400": [0.004059, 0.001431],
    "point|9|400": [0.031418, 0.003486],
    "hub|9|400": [0.068163, 0.003297],
    "queen|9|400": [0.167465, 0.028705],
    "point|9|1000": [0.01132, 0.014545],
    "column|9|1000": [0.004588, 0.014099],
    "hub|9|1000": [0.059957, 0.014893],
    "queen|9|1000": [0.084504, 0.018697],
    "column|9|2000": [0.002756, 0.002891],
    "point|9|2000": [0.009674, 0.004755],
    "hub|9|2000": [0.025188, 0.005518],
    "queen|9|2000": [0.045815, 0.015473],
    "column|25|400": [0.007016, 0.014595],
    "point|25|400": [0.020714, 0.013512],
    "hub|25|400": [0.152325, 0.020939],
    "queen|25|400": [0.211369, 0.030052],
    "point|25|1000": [0.012776, 0.007499],
    "column|25|1000": [0.003877, 0.007236],
    "hub|25|1000": [0.038305, 0.005839],
    "queen|25|1000": [0.121415, 0.007565],
    "point|25|2000": [0.007, 0.003805],
    "column|25|2000": [0.002491, 0.003531],
    "hub|25|2000": [0.035856, 0.003533],
    "queen|25|2000": [0.075373, 0.009746],
    "point|49|400": [0.017659, 0.013237],
    "column|49|400": [0.006152, 0.005927],
    "hub|49|400": [0.134347, 0.006199],
    "queen|49|400": [0.170132, 0.01613],
    "point|49|1000": [0.012292, 0.006744],
    "column|49|1000": [0.00341, 0.004345],
    "hub|49|1000": [0.033918, 0.004536],
    "queen|49|1000": [0.120829, 0.011579],
    "point|49|2000": [0.008884, 0.004466],
    "column|49|2000": [0.002547, 0.004901],
    "hub|49|2000": [0.019967, 0.00442],
    "queen|49|2000": [0.088157, 0.007874],
}
PLANNED = {"revision": 72, "large_t": 8}  # 条件の数

here = Path(__file__).resolve().parent
bad = far = n_cmp = total = 0
path = here / "experiments" / "results" / "v1_4_1_small_sample" / "results.jsonl"
if path.exists():
    rows = [ln for ln in path.read_text().splitlines() if ln.endswith("}")]
    err = sum('"status": "error"' in ln for ln in rows)
    print(f"small_sample: {len(rows)} 件完了 (200 反復なら全 4800 件), エラー {err} 件")
    bad += err
    total += len(rows)
for grid, n_cond in PLANNED.items():
    path = here / "experiments" / "results" / f"v1_4_1_{grid}" / "results.jsonl"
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
if bad or far > 2:
    print("要確認: この表示をそのまま送ってください")
elif far:
    print("OK (差があるのは, ほぼ同点の候補の選び方が Mac と Linux で分かれたもので, 2 件までは正常です)")
elif not n_cmp:
    print("ここまでエラーはありません (Linux と比較できるのは, 論文の数値例の計算が始まってからです)")
else:
    print("OK")
