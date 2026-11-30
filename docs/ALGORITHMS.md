# Algorithms

All three take an array `a` of N daily log returns and return the best sum with the left and right indices of the block. The block holds at least one element.

## Brute force, Θ(N²) time, O(1) space

    BRUTE-FORCE(a, N)
      best <- a[0], bestL <- 0, bestR <- 0
      for i <- 0 to N-1
        run <- 0
        for j <- i to N-1
          run <- run + a[j]
          if run > best then best <- run, bestL <- i, bestR <- j
      return (best, bestL, bestR)

Correctness. The loops visit every pair (i, j) with i <= j. Each pair names one block and `run` holds its sum. The algorithm keeps the largest sum seen.

Cost. N(N + 1)/2 additions. No early exit exists, so every input costs the same.

## Divide and conquer, Θ(N log N) time, O(log N) space

    SOLVE(a, lo, hi)
      if lo = hi then return (a[lo], lo, lo)
      mid <- floor((lo + hi) / 2)
      L <- SOLVE(a, lo, mid)
      R <- SOLVE(a, mid + 1, hi)
      C <- CROSSING(a, lo, mid, hi)
      return the triple with the largest sum among L, R, C

    CROSSING(a, lo, mid, hi)
      sum <- 0, leftBest <- -infinity
      for i <- mid downto lo
        sum <- sum + a[i]
        if sum > leftBest then leftBest <- sum, li <- i
      sum <- 0, rightBest <- -infinity
      for j <- mid + 1 to hi
        sum <- sum + a[j]
        if sum > rightBest then rightBest <- sum, rj <- j
      return (leftBest + rightBest, li, rj)

Correctness. Induction on range length. Any block lies in the left half, in the right half, or across the midpoint. A crossing block is a suffix of the left half plus a prefix of the right half, chosen independently, so the best crossing sum is the best suffix plus the best prefix.

Cost. T(N) = 2T(N/2) + Θ(N). Master Theorem case 2 gives Θ(N log N). The algorithm makes 2N - 1 calls. Recursion depth is ceil(log2 N) + 1.

## Kadane's algorithm, Θ(N) time, O(1) space

    KADANE(a, N)
      best <- cur <- a[0], start <- bestL <- bestR <- 0
      for i <- 1 to N-1
        if cur < 0 then cur <- a[i], start <- i
        else cur <- cur + a[i]
        if cur > best then best <- cur, bestL <- start, bestR <- i
      return (best, bestL, bestR)

Correctness. After step i, `cur` is the best sum of a block ending at i and `best` is the best sum inside a[0..i]. A negative `cur` only lowers later sums, so the block restarts there.

Cost. N - 1 loop steps with constant work each.

## Lower bound

No algorithm reads fewer than N values. If an algorithm skips a[k], set a[k] to a huge positive value and the answer must change. The problem needs Ω(N) time, and Kadane's algorithm meets the bound.

## Efficiency versus hardness

The problem lies in P. Brute force is slow because of design and not because the problem is hard. Dropping the contiguity rule gives Subset Sum, which is NP-complete.
