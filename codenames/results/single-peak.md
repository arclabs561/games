# When to stop raising the count

Keep the clue fixed. If asking for three words is worse than asking for two, can asking for four be better? **No, for a single Luce guesser.** Averaging two guessers can reverse the answer.

Use the [turn value](mathematics.md) in [luce.py](../luce.py). Each of the $m$ team words has a fixed positive weight $w_{i}$. Wrong words of kind $a$ have total weight $W_{a}$ and fixed cost $c_{a} \ge 0$. Put $B=\sum_{a} W_{a}$ and $D=\sum_{a} c_{a} W_{a}$. If $B=0$, every pick succeeds. Otherwise we will show that $R(n)$ for $0\le n\le m$ has a unique maximum or two adjacent equal maxima. Once the value drops it keeps dropping.

Imagine guessing until the first mistake. Write $K$ for the number of successes before it and $q_{k}=\Pr(K\ge k)$. Raising the limit from $k$ to $k+1$ earns a point if the next pick succeeds and costs an average of $D/B$ if it is the first mistake. The relative weights among wrong words never change. Thus

$$
R(k+1)-R(k)=q_{k+1}-\frac{D}{B}\Pr(K=k).
$$

## Exponential clocks

Give each word an independent exponential clock with rate equal to its weight. The first to ring wins with probability proportional to its rate. By memorylessness the clocks left over start afresh, so their order gives Luce sampling without replacement. The first wrong clock rings at time $T$, an exponential time of rate $B$ independent of the team clocks.

Let $S$ be the team set before $T$, and let $r(S)$ be the total team weight outside $S$. For a particular set $A$ of size $k$, let $p(A)$ be the chance that the first $k$ picks are exactly those words in any order. After that start the next pick either ends the run or continues it. Hence

$$
\Pr(S=A)=p(A)\frac{B}{B+r(A)},\qquad
q_{k+1}=\sum_{|A|=k} p(A)\frac{r(A)}{B+r(A)}.
$$

Write $\bar r_{k}=E[r(S)\mid K=k]$. Substitution gives

$$
R(k+1)-R(k)=\frac{\Pr(K=k)}{B}(\bar r_{k}-D).
$$

The prefactor is positive. It suffices to show that $\bar r_{k}$ strictly decreases. Removing a word reduces the remaining weight on any one run, but here we are comparing **different runs** that end at different counts.

## A weighted subset lemma

Give each subset of size $k$ a probability proportional to $\prod_{i\in S}z_{i}$ for positive $z_{i}$. Write $I_{i}$ for its inclusion indicators and $e_{j}$ for the sum of all products of $j$ distinct weights, with $e_{0}=1$ and $e_{j}=0$ outside the possible range.

We need $e_{j}^2\ge e_{j-1}e_{j+1}$. Compare coefficients of a monomial in the two products. The squared variables must occur in both factors. Of the $2s$ variables that occur once, the first factor takes $s$ on the left and $s-1$ on the right. There are at least as many choices on the left, since $\binom{2s}{s}\ge\binom{2s}{s-1}$.

Two consequences follow.

1. The chance of including each word is nondecreasing in $k$. For $0<k<m$, omit word $i$ when forming the following $e_{j}$. Then $\Pr(I_{i}=1)=z_{i}/(z_{i}+e_{k}/e_{k-1})$, and the quotient decreases with $k$. The endpoint chances are zero and one.
2. Distinct indicators have nonpositive covariance. Omitting $i,j$ from the polynomials in the numerator, the covariance is $z_{i} z_{j}(e_{k-2}e_{k}-e_{k-1}^2)$ divided by the square of the full normalizing sum. Each row of the covariance matrix sums to zero because $\sum_{i} I_{i}=k$.

## Conditioning on the wrong clock

Fix $T=t>0$. Each team clock has rung independently with probability $1-\exp(-w_{i} t)$. Given also $K=k$, the set has the law above with odds $z_{i}(t)=\exp(w_{i} t)-1$. Let $H(k,t)$ be its mean selected weight.

**At fixed time, a larger set takes more weight.** Each inclusion probability is nondecreasing and their sum rises by one. Thus $H(k+1,t)-H(k,t)\ge\min_{i} w_{i}>0$.

**At fixed size, a later time favors heavier words.** The derivative of $\log z_{i}(t)$ is $g_{t}(w_{i})=w_{i}/(1-\exp(-w_{i} t))$, increasing in $w_{i}$ because $\exp(u)\ge1+u$. Differentiate the normalized finite sum. The second line uses the zero row sums.

$$
\begin{aligned}
\partial_{t} H
&=\mathrm{Cov}\left(\sum_{i} w_{i} I_{i},\sum_{i} g_{t}(w_{i})I_{i}\right)\\
&=-\sum_{i<j}\mathrm{Cov}(I_{i},I_{j})(w_{i}-w_{j})(g_{t}(w_{i})-g_{t}(w_{j}))\ge0.
\end{aligned}
$$

**Larger sets tend to have later times.** The conditional density of $T$ given $K=k$ is proportional to

$$
B\exp\left(-(B+\sum_{i} w_{i})t\right)e_{k}(z(t)).
$$

The ratio of successive densities is therefore a positive constant times $e_{k+1}/e_{k}$. This quotient is nondecreasing in every coordinate. With $e_{j}^{(-i)}$ omitting coordinate $i$, its derivative in $z_{i}$ is

$$
\frac{(e_{k}^{(-i)})^2-e_{k-1}^{(-i)}e_{k+1}^{(-i)}}{e_{k}(z)^2}\ge0.
$$

All the odds increase with $t$. The density ratio can cross one only from below, so every upper tail probability weakly increases from size $k$ to $k+1$.

First increase the size in $H$ while keeping the time distribution fixed. The mean strictly rises. Then switch to the later time distribution. The mean cannot fall. Subtracting from the total team weight gives $\bar r_{k+1}<\bar r_{k}$, as required. Equivalently, the chance of another success given $k$ successes is $q_{k+1}/q_{k}=\bar r_{k}/(B+\bar r_{k})$ and strictly decreases.

## Why averaging can fail

Try three team words and one assassin of weight 1 and cost 3. One guesser gives the team words weights (100, 0.001, 0.001), the other (100, 100, 100). The equal average of their turn values for counts 1, 2 and 3 goes from 0.974 down to −0.019 and back up to 0.454. [The test](../../tests/test_codenames.py) computes all three values directly.

In that example, stopping at one still gives the best answer. Try the very same guessers with the first partner one time in three and the second partner twice in three. Now the stopping rule costs you points.

| Partner | Ask for one | Ask for two | Ask for three |
|---|---:|---:|---:|
| Recognizes one connection | 0.960 | −2.002 | −2.008 |
| Recognizes all three | 0.987 | 1.964 | 2.916 |
| Before you know who is guessing | 0.978 | 0.642 | **1.275** |

Why is the third pick so much safer? The first partner usually finds the obvious word and then hits the assassin. That mistake is already in the bill for two. Almost nobody from that group is still playing when the third pick arrives. The second partner usually gets through to the third pick and earns another point. You have changed the mix of people still guessing without changing either person's preferences.

Let p be the fraction of turns with the first partner. For each extra count, compare its value with asking for one. If the second partner gains g and the first loses L, the change is (1 − p)g − pL. It switches sign at g/(g + L). The thresholds for two and three are about 24.8% and 39.4%. **Between them, two is worse than one and three is better than either.** These are example weights, not estimated player frequencies.

Stopping at the first decrease is safe for a fixed clue and guesser, even after subtracting a fixed penalty for a rare clue. An ensemble must consider later counts too. The proof assumes that weights and costs stay fixed as the count and the preceding picks vary.
