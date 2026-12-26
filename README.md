# Moonshot railway entry

Practice score: **82.9** (real railway beaten in 5/5 practice cities).

Recipe: Read the 1 km people grid, pick a coverage target from population-weighted median cell density (80% below 3,000 people/km2, 86% from 3,000 to 10,000, 90% above), and build a 2-edge-connected Delaunay backbone over the 50 peaks refined to a 1.36 mean peak-detour ratio. Then greedily grow a population-per-km coverage tree from that backbone to the chosen target and prune stranded leaf branches, deterministically using only the input people and peaks.

Biggest track saving: Making the coverage target density-adaptive instead of fixed at 89% cut practice track from 3,346 km to 2,937 km (409 km, 12%); Berlin fell from 623 to 466 km and Warsaw from 698 to 517 km while all three gates still passed.

Expected failure mode: An unseen city whose real railway covers a larger share than its density tier assumes (a sparse city above 80%, medium-density above 86%, or ultra-dense above 90%), or whose real mean detour is under 1.36; the density tiers are a heuristic and may also overspend on dense low-coverage cities.

Run: `python entry.py city.json network.json` (Python 3.12; numpy, scipy, networkx).
