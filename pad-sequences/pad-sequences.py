
import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns a NumPy array of shape (N, L).
    """

    # Step 1: Handle empty input
    if not seqs:
        return np.empty((0, 0), dtype=int)

    # Step 2: Determine target length
    if max_len is None:
        max_len = max(len(seq) for seq in seqs)

    # Step 3: Create output array filled with pad_value
    result = np.full((len(seqs), max_len), pad_value, dtype=int)

    # Step 4: Copy tokens into the output array
    for i, seq in enumerate(seqs):
        length = min(len(seq), max_len)
        result[i, :length] = seq[:length]

    return result
