def merge_once(tokens):
    # tokens: a list of symbols, like ["h", "u", "g", "_", "p", "u", "g"]
    # glue ONE kind of neighbour pair into a new symbol, everywhere it fits
    # return the new list of symbols
    from itertools import pairwise
    from collections import Counter
    if len(tokens) < 2:
        return tokens
    pairs = Counter()
    last = {}  # pair -> position where it was last counted
    for i, pair in enumerate(pairwise(tokens)):
        if last.get(pair) != i - 1:  # skip if it overlaps the one just counted
            pairs[pair] += 1
            last[pair] = i
    common, _ = pairs.most_common(1)[0]
    new = []
    i = 0
    tokens += ["END"]
    while i < len(tokens) - 1:
        a = tokens[i]
        b = tokens[i + 1]
        if (a, b) == common:
            new.append("".join(common))
            i += 2
        else:
            new.append(a)
            i += 1
    return new

