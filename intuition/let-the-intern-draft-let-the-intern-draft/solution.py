def accept(draft, big_choice):
    # draft: the next words the small model guessed, in order, e.g. ["fox", "jumped", "on"]
    # big_choice: what the big model would write at each spot, given the draft before it; one longer than draft
    # return the words to add to the text this round
    ans = []
    i = 0
    while i < len(draft):
        if draft[i] != big_choice[i]:
            break
        i += 1
    return big_choice[: i+1]
