def chance_if_switch(doors, opened, host_knows):
    # doors: how many doors there are; the prize is behind one at random, and you picked door 1
    # opened: how many of the other doors the host opened, all of them empty
    # host_knows: True if the host knows where the prize is (he only opens empty doors), False if he opened doors at random and they happened to be empty
    # return the chance you win if you switch to one particular other door that's still closed
    if host_knows:
        return (1 - 1 / doors) / (doors - opened - 1)
    else:
        return 1 / (doors - opened)
