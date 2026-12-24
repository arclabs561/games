# Does gene-level credit beat scoring each team alone? Written before scoring, 23 Dec 2026.
Data in hand: 1,020 ordered trios from 14 members, 4 starts each (REVIEW-S, older trainer, level 100, IVs per exp3).
Estimators using only the first n of those starts (n = 1, 2, 4), after subtracting each start's mean over all trios:
 raw: the trio's own mean. genes: ridge on member, member-in-slot and member-pair indicators, fitted to all trios' n-start means, penalty by
 5-fold CV on those same means. blend: genes + shrink*(raw - genes), shrink from the variance split between starts.
Truth: 48 fresh starts REVIEW6. Set R: 120 trios drawn at random (seed REVIEW6). Primary: Spearman with truth on R, genes minus raw at n = 2,
bootstrap over trios. Secondary: mean fresh score of the top 20 of all 1,020 by each estimator at n = 2 and n = 4.
No tuning on truth. Same trainer as the training starts. Additive credit can fail if synergy matters; report that if it happens.
