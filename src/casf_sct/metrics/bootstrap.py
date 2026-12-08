import numpy as np

TEST_METRICS = (
    'MAE_HU', 'RMSE_HU', 'PSNR_dB', 'nRMSE', 'SSIM',
    'bone_MAE_HU', 'air_MAE_HU', 'other_tissue_MAE_HU',
    'bone_Dice', 'air_Dice', 'Gz_MAE_HU_per_mm',
)
CORE_DIRECTIONS = {
    'MAE_HU': 'lower',
    'RMSE_HU': 'lower',
    'nRMSE': 'lower',
    'PSNR_dB': 'higher',
    'SSIM': 'higher',
}


ALL_METRIC_DIRECTIONS = {
    **CORE_DIRECTIONS,
    "bone_Dice": "higher",
    "air_Dice": "higher",
}


def stratified_bootstrap(new_rows: list[dict], ctrl_rows: list[dict], draws: int = 10000) -> dict:
    if [(r["case_uid"], r["center"]) for r in new_rows] != [(r["case_uid"], r["center"]) for r in ctrl_rows]:
        raise ValueError("unmatched patient/center order in paired bootstrap")
    res = {"delta_convention": "new_minus_control", "draws": draws, "seed": 42, "metrics": {}}
    for m in TEST_METRICS:
        elig = [(a, b) for a, b in zip(new_rows, ctrl_rows) if a[m] is not None and b[m] is not None]
        if not elig:
            res["metrics"][m] = {"patients": 0, "mean_delta": None, "CI95": None, "centers": {}}
            continue
        delta = np.array([a[m] - b[m] for a, b in elig], dtype=np.float64)
        rng = np.random.default_rng(42)
        means = np.zeros(draws, dtype=np.float64)
        centers = {}
        for c in sorted({a["center"] for a, _ in elig}):
            idx = np.array([i for i, (a, _) in enumerate(elig) if a["center"] == c])
            samp = idx[rng.integers(0, len(idx), size=(draws, len(idx)))]
            means += delta[samp].sum(axis=1) / len(elig)
            centers[c] = {"patients": int(len(idx)), "mean_delta": float(delta[idx].mean())}
        higher_better = ALL_METRIC_DIRECTIONS.get(m, "lower") == "higher"
        res["metrics"][m] = {
            "patients": int(len(elig)),
            "mean_delta": float(delta.mean()),
            "CI95": np.quantile(means, [0.025, 0.975]).tolist(),
            "improved_patients": int((delta > 0).sum() if higher_better else (delta < 0).sum()),
            "centers": centers,
        }
    return res

