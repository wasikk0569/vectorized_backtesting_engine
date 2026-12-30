import pandas as pd
from sktime.split import SlidingWindowSplitter, ExpandingWindowSplitter

def walk_forward(
    data: pd.DataFrame,
    is_window="365D",
    oos_window="90D",
    step="90D",
    anchored=False,
):
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Data index must be DatetimeIndex")

    if not data.index.is_monotonic_increasing:
        raise ValueError("Data index must be sorted")

    if data.index.has_duplicates:
        raise ValueError("Duplicate timestamps found")

    if data.empty:
        raise ValueError("Data is empty")

    is_delta = pd.Timedelta(is_window)
    oos_delta = pd.Timedelta(oos_window)
    step_delta = pd.Timedelta(step)

    if min(is_delta, oos_delta, step_delta) <= pd.Timedelta(0):
        raise ValueError("Window durations must be positive")

    if step_delta != oos_delta:
        raise ValueError("Step must equal OOS window to avoid gaps/overlaps")

    index = data.index

    # Convert time durations into observation counts
    is_end = index[0] + is_delta
    is_size = index.searchsorted(is_end)

    oos_size = max(
        1,
        index.searchsorted(index[0] + oos_delta) - 0
    )

    step_size = oos_size

    if is_size >= len(data):
        raise ValueError("Insufficient data for IS window")

    if anchored:
        splitter = ExpandingWindowSplitter(
            initial_window=is_size,
            fh=list(range(1, oos_size + 1)),
            step_length=step_size,
        )
    else:
        splitter = SlidingWindowSplitter(
            window_length=is_size,
            fh=list(range(1, oos_size + 1)),
            step_length=step_size,
        )

    windows = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(data), start=1
    ):
        windows.append({
            "fold": fold,
            "is": data.iloc[train_idx].copy(),
            "oos": data.iloc[test_idx].copy(),
        })

    return windows
