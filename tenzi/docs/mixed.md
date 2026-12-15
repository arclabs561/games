Suppose you may keep several faces. Ten dice show **1, 1, 2, 2, 3, 4, 5, 6, 7, 8**. Keep the ones and you could finish on the next roll. Keep both pairs and you give up that chance, but either pair could grow into a large group. The usual one-face rule forbids the second choice.

With ten ten-sided dice, the better choice depends on how many rerolls remain. After the next throw, keep a largest group each time.

| Rerolls left | Keep one pair | Keep both pairs |
|---|---:|---:|
| 9 | {{mixed.ten_sided.chances.9.one_pair:.6%}} | {{mixed.ten_sided.chances.9.two_pairs:.6%}} |
| 10 | {{mixed.ten_sided.chances.10.one_pair:.6%}} | {{mixed.ten_sided.chances.10.two_pairs:.6%}} |

These are the chances of finishing before the rolls run out. Switching is optimal from every roll with one through nine rerolls left. With ten left, keeping both pairs wins by about {{mixed.ten_sided.chances.10.gain_points:.5f}} percentage points. Ten nine-sided dice give the same reversal at {{mixed.nine_sided.first_exception}} rerolls. Thus switching is not always best when mixed keeps are allowed.

**Eight-sided dice behave differently.** On the same displayed roll, keeping both pairs raises the mean size of the next largest group from {{mixed.eight_sided.next_roll.one_pair.mean_largest:.3f}} to {{mixed.eight_sided.next_roll.two_pairs.mean_largest:.3f}}. The gains come from small groups at the expense of big ones.

| On the next roll | Keep one pair | Keep both pairs |
|---|---:|---:|
| At least three alike | {{mixed.eight_sided.next_roll.one_pair.three_or_more:.2%}} | {{mixed.eight_sided.next_roll.two_pairs.three_or_more:.2%}} |
| At least five alike | {{mixed.eight_sided.next_roll.one_pair.five_or_more:.2%}} | {{mixed.eight_sided.next_roll.two_pairs.five_or_more:.2%}} |

With ten eight-sided dice, switching still gives the best chance of finishing by **every deadline**, even with mixed keeps allowed. The proof checks payoffs after one further roll. Its {{mixed.eight_sided.certificate.action_checks}} exact inequalities cover {{mixed.eight_sided.certificate.keeps}} possible keeps and ten functions of the largest group<!--raw-typst  (@sec-eight)-->.
