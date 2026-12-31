"""Which Pokemon are good to have."""


def strength(t, belief):
    good = belief("species", t.names["species"], 0.5)
    return good[t.species].sum(1)
