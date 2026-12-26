import numpy as np

def importance(times_in_doc, docs_with_word, total_docs):
    # times_in_doc: how often this document uses the word
    # docs_with_word: how many documents in the library use it
    # total_docs: how many documents the library has
    # return how important the word is to this document
    return times_in_doc * np.log(total_docs / docs_with_word)
