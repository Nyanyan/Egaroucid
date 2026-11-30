"""Paper terminology for history model figures and tables."""

SERIES_LABELS = {
    "A": "レベル21-通常モデル",
    "B": "通常モデル-レベル1",
    "C": "通常モデル-石損モデル",
    "D": "レベル1-石損モデル",
}
MODEL_LABELS = {"normal_h5": "通常モデル", "loss_h5": "石損モデル"}


def policy_name(name):
    if name in MODEL_LABELS:
        return MODEL_LABELS[name]
    if name.startswith("L"):
        return f"Egaroucid レベル{name[1:]}"
    return f"{SERIES_LABELS[name[0]]} α={name[1:]}"
