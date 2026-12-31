"""What each Pokemon should carry: a part may be good on all, and more or less so on one species."""


def strength(t, belief):
    def part(name, has, on_one):
        of_all = belief(name, t.names[name], 0.1)
        of_one = belief(f"species_{name}", t.names[f"species_{name}"], 0.1)
        return (of_all[has] + of_one[on_one]).reshape(t.n, -1).sum(1)

    return (
        part("move", t.move, t.species_move)
        + part("item", t.item, t.species_item)
        + part("ability", t.ability, t.species_ability)
        + part("nature", t.nature, t.species_nature)
    )
