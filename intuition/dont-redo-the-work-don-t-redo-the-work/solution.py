def work_to_write(prompt_length, new_words):
    # prompt_length: how many words the prompt has
    # new_words: how many words the model writes after it, one at a time
    # return how many words' keys and values it works out in all
    # return (1 + new_words) * new_words / 2 + (new_words + 1) * prompt_length
    return prompt_length + new_words
