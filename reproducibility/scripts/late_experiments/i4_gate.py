import json,sys
from multiprocessing import Pool
sys.path.insert(0,"~/Desktop/Zero-Shot-models-Logistics/dataset/pipeline")
import db
from two_model_gate import PerImageMatches,paired_bootstrap
W="~/claude_review_ctrl"
reg=db.load_class_registry(); print({c["class_idx"]:c["name"] for c in reg},flush=True)
for c in json.load(open(W+"/results3.json"))["item4"]["cmp"]:
    print("CMP",c["seed"],c["pair"],{k:("+" if v[0]>0 else "-" if v[1]<0 else "0") for k,v in c["ci"].items()},flush=True)
gt=json.load(open(W+"/preds/gt_loco.json")); cats={c["name"]:c["id"] for c in gt["categories"]}
def run(k):
    base=PerImageMatches(gt,json.load(open(W+"/preds/base.json"))["loco"])
    m=PerImageMatches(gt,json.load(open(f"{W}/preds/{k}.json"))["loco"])
    out={n:paired_bootstrap(base,m,c,c)[2:] for n,c in cats.items()}
    return k,out
if __name__=="__main__":
    ks=[f"i4_{a}_s{s}" for a in "HFT" for s in range(3)]
    with Pool(9) as p:
        for k,o in p.imap(run,ks):
            fails=[n for n,(lo,hi) in o.items() if hi< -0.01]
            print("GATE",k,"pass" if not fails else "fail",fails,{n:[round(lo,3),round(hi,3)] for n,(lo,hi) in o.items()},flush=True)
    print("I4GATE DONE",flush=True)
