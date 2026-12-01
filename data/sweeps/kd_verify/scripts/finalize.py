"""Primary outcome = literal spec: net displacement on the gait-onset heading over 20 s.
Secondary = progress integrated along the instantaneous heading (robust to turning)."""
import csv, sys
p = sys.argv[1] + "/results.csv"
rows = list(csv.DictReader(open(p)))
if "outcome_path_heading" not in rows[0]:
    for r in rows:
        r["outcome_path_heading"] = r["outcome"]
        if r["outcome"] in ("WALK", "STAND"):
            r["outcome"] = "WALK" if float(r["fwd_disp_initial_heading_m"]) >= 0.2 else "STAND"
    keys = list(rows[0].keys())
    keys.insert(keys.index("outcome") + 1, keys.pop(keys.index("outcome_path_heading")))
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
diff = [(r["amp_deg"], r["Kd"], r["perturb_id"], r["outcome"], r["outcome_path_heading"]) for r in rows if r["outcome"] != r["outcome_path_heading"]]
print(sys.argv[1], "spec vs path-heading disagreements:", diff)
