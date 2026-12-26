# Moonshot railway entry

Practice score: **94.4** (real railway beaten in 5/5 practice cities).

Recipe: Build a 2-edge-connected Delaunay backbone over the 50 population peaks, refine it to a mean peak-detour ratio of 1.36, then greedily grow a population-per-km coverage tree from that backbone to 89% of residents and prune dead coverage leaves. It is deterministic and uses only the input people and peaks.

Biggest track saving: Raising the backbone mean-detour cap from 1.30 to 1.36 saved about 16 km of backbone track on average across the practice cities (Berlin 12.5, Madrid 16.6, Seoul 25.2, Vienna 14.3, Warsaw 13.5 km).

Expected failure mode: An unseen dense city whose real railway already covers more than 89% of residents, or whose real mean detour is below my 1.36 cap; the fixed 89% target will also waste track on low-coverage car-oriented cities.

Run: `python entry.py city.json network.json` (Python 3.12; numpy, scipy, networkx).
