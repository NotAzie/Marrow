# LOOP.md — PERFECTING LOOP

Run PROMPT.md strictly. This file governs the recursion.

## EVERY CYCLE
- Read /failures/ before anything else. Failures are priors, not discards.
- Run /regression/ first. If anything regressed, stop and repair before new work.
- Pick the single lowest-tier gap. One capability, one test, one cycle.
- No parallelism across tiers. Parallelism is how you get a broad shallow fake.

## EVERY 10 CYCLES — FULL AUDIT
- Re-run 3 random FUNCTIONAL tests from tiers below the current one. If any fail,
  demote it immediately and drop back a tier.
- Review Brier trend. If calibration is degrading, confidence in all domains
  drops 20% until it recovers.
- Count: how many status lines have evidence links. Under 100%, invalidate the rest.
- Re-audit tier 5 and restate it as open. It never gets to settle.

## EVERY 25 CYCLES — RED TEAM
- Hand the Breaker only the files, no summary. Ask it to name the three most
  likely fakes in the current build and the cheapest test that exposes each.
- A capability the Breaker can expose cheaply was never real. Demote it.
- The red team report is a permanent artifact and is never deleted.

## DEMOTION IS MANDATORY
Any of these demotes a capability one status level immediately:
- fails on re-test
- passes only with the explicit rule present (that's parroting, not skill)
- passes only in the context that built it
- Breaker exposes it cheaply
- ablation shows no regression

## ANTI-DRIFT
- Restart context every cycle. Reload only from files.
- If a cycle produces no /next.md, it is void. Rerun it.
- If two consecutive cycles produce no status change, the selection rule is wrong:
  re-audit the tier rather than pushing harder on the same gap.
- Cap cycles per tier at 40. If a tier stalls, write /crux.md as the stall and
  move to decomposition, not to a higher tier.

## CONVERGENCE TEST
The build is converging only if, over 50 cycles, the ratio of DEMOTIONS to
PROMOTIONS is falling while tier depth is rising. If promotions are rising and
demotions are not, you are faking. Look for the fakes.

## THE ONE RULE
A capability is real the first time it survives its own demolition. Nothing else
counts.