def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    # Write code here
    count = {}
    for sentence in sentences:
        for char in sentence:
            count[char] = count.get(char, 0) + 1
    return count
    pass