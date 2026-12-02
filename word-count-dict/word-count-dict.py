def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    # Write code here
    tokens = [word for sen in sentences for word in sen]
    counter = {}
    for token in tokens:
        if token not in counter:
            counter[token] = 1
        else:
            counter[token] +=1
    return counter