import json,collections
o=json.load(open("~/claude_review_ctrl/gate_study.json"))
M=o["models"]; L=list(next(iter(M.values()))["W1"].keys())
def g0(e): return not any(e["W1"][c]["ci"][1]< -0.01 for c in L)
def g1(e,d): return all(e["W1"][c]["ci"][0]> -d for c in L)
def truth(e,d): return any(e["W4"][c]["d"]< -d for c in L)
def truth_ci(e,d): return any(e["W4"][c]["ci"][1]< -d for c in L)
def full(e,d): return not any(e["W4"][c]["ci"][1]< -0.01 for c in L) # G0 rule applied on W4
def table(E,label):
    print(f"== {label}: n={len(E)}")
    for name,rule,d in [("G0 current (d=.01)",g0,.01)]+[(f"G1 d={d}",lambda e,d=d:g1(e,d),d) for d in (.01,.02,.03)]:
        for td in sorted({.01,d}):
            p=[rule(e) for e in E.values()]; t=[truth(e,td) for e in E.values()]; tc=[truth_ci(e,td) for e in E.values()]
            fa=sum(a and b for a,b in zip(p,t)); fr=sum((not a) and (not b) for a,b in zip(p,t))
            fac=sum(a and b for a,b in zip(p,tc))
            print(f"  {name:20s} truth d={td}: pass {sum(p)}/{len(p)} | regressed on W4 {sum(t)} | false accept {fa} | false reject {fr} | (CI-truth regressed {sum(tc)}, false accept {fac})")
table(M,"per model")
groups=collections.defaultdict(list)
for n in M: groups[n.rsplit("_s",1)[0]].append(n)
print("== seed consistency (per batch): batches with mixed decisions")
for name,rule in [("G0",g0)]+[(f"G1 {d}",lambda e,d=d:g1(e,d)) for d in (.01,.02,.03)]:
    mixed=[g for g,ms in groups.items() if len({rule(M[m]) for m in ms})>1]
    print(f"  {name}: {len(mixed)}/{len(groups)} mixed: {mixed}")
table(o["groups"],"G2 seed-pooled (rules applied to pooled CI)")
print("== per batch details (W1 pooled lower CI min over classes, W4 mean diff min over classes, per-seed G0 passes)")
for g,e in sorted(o["groups"].items()):
    worst1=min(L,key=lambda c:e["W1"][c]["ci"][0]); worst4=min(L,key=lambda c:e["W4"][c]["d"])
    print(f"  {g:14s} seeds {len(e['members'])} G0 pass {sum(g0(M[m]) for m in e['members'])} | W1 pooled CI worst {worst1} [{e['W1'][worst1]['ci'][0]:+.3f},{e['W1'][worst1]['ci'][1]:+.3f}] | W4 worst {worst4} {e['W4'][worst4]['d']:+.3f}")
print("== G3 new class floor 0.10")
fl=0.10
for n,e in sorted(o["g3"].items()):
    pooled=e["pooled"]>=fl; per=e["lab"]>=fl and e["roboflow"]>=fl
    flag="" if pooled==per else "  <-- differs"
    print(f"  {n:16s} lab {e['lab']:.3f} robo {e['roboflow']:.3f} pooled {e['pooled']:.3f}"+(f" arm {e['arm']:.3f}" if 'arm' in e else "")+flag)
print("models where G0 decision on W1 differs from same rule on W4:",sum(g0(e)!=full(e,0) for e in M.values()),"of",len(M))
