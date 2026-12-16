import json, collections, csv, sys
K = {k["id"]: k for k in json.load(open(sys.argv[1]))}
V = {r[0]: (r[1], r[2]) for r in csv.reader(open(sys.argv[2]), delimiter="\t")}
assert set(K) == set(V)
def stats(ids):
    c = collections.Counter((K[i]["human"][0].upper(), V[i][0]) for i in ids)
    aa, rr, ar, ra = c[("A", "A")], c[("R", "R")], c[("A", "R")], c[("R", "A")]
    n = aa + rr + ar + ra; acc = (aa + rr) / n
    pe = ((aa + ar) * (aa + ra) + (rr + ra) * (rr + ar)) / n / n
    kappa = (acc - pe) / (1 - pe) if pe < 1 else float("nan")
    rec_rej = rr / (rr + ra) if rr + ra else float("nan")   # of the frames the human rejected, share Claude rejected
    prec_rej = rr / (rr + ar) if rr + ar else float("nan")  # of the frames Claude rejected, share the human rejected
    return dict(n=n, human_A=aa + ar, human_R=rr + ra, both_A=aa, both_R=rr, human_A_claude_R=ar, human_R_claude_A=ra,
                accuracy=acc, kappa=kappa, reject_recall=rec_rej, reject_precision=prec_rej)
out = {"all": stats(K)}
for s in ("arm", "platform_sep", "platform_lowthr"):
    out[s] = stats([i for i in K if K[i]["set"] == s])
out["disagreements"] = [{"id": i, "set": K[i]["set"], "human": K[i]["human"], "claude": V[i][0], "reason": V[i][1]}
                        for i in sorted(K) if K[i]["human"][0].upper() != V[i][0]]
json.dump(out, open(sys.argv[3], "w"), indent=1)
for k, v in out.items():
    if k != "disagreements": print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
print("disagreements:", len(out["disagreements"]))
for d in out["disagreements"]: print(" ", d["id"], d["set"], "human", d["human"], "claude", d["claude"], "|", d["reason"])
