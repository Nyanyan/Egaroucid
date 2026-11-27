"""Pack ordered game records into current-player-relative board histories."""

import numpy as np

from board_symmetry import TABLES, TRANSFORM_MAPS, transform_bits
from policy_data import BIT_MASKS


HISTORY_STAGE = "policy_history_split"


def history_dtype(history_plies):
    return np.dtype([("boards", "<u8", (history_plies + 1, 2)), ("policy", "i1")])


def pack_histories(samples, game_ids, indices, history_plies):
    """Use full chronological records before drawing rows or augmenting positions."""
    result = np.zeros(len(indices), dtype=history_dtype(history_plies))
    current_colors = samples["color"][indices]
    current_ids = game_ids[indices]
    result["policy"] = samples["policy"][indices]
    for lag in range(history_plies + 1):
        previous_indices = indices - lag
        valid = (previous_indices >= 0) & (game_ids[np.maximum(previous_indices, 0)] == current_ids)
        previous = samples[previous_indices[valid]]
        same_color = previous["color"] == current_colors[valid]
        result["boards"][valid, lag, 0] = np.where(same_color, previous["player"], previous["opponent"])
        result["boards"][valid, lag, 1] = np.where(same_color, previous["opponent"], previous["player"])
    return result


def augment_histories(rows):
    """Apply one square symmetry to the label and every board of a row."""
    augmented = np.empty((len(rows), len(TABLES)), dtype=rows.dtype)
    for i, (mapping, tables) in enumerate(zip(TRANSFORM_MAPS, TABLES)):
        augmented["boards"][:, i] = transform_bits(rows["boards"], tables)
        augmented["policy"][:, i] = mapping[rows["policy"]]
    return augmented.reshape(-1)


def history_features(rows, history_plies):
    boards = rows["boards"][:, :history_plies + 1]
    return ((boards[..., None] & BIT_MASKS) != 0).reshape(len(rows), 128 * (history_plies + 1)).astype(np.float32)
