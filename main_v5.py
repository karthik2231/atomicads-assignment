"""V5 candidate: replay a checked V4 base and regenerate every required CSV.

Default is replay of the saved BGE-backed V4 records. --base-dir can use
a separate complete fresh V4 inference run (never writes to the base).
No model inference, network access, cache writes, or annotation mutations in replay.
"""
from __future__ import annotations
import argparse, hashlib, json, csv, sqlite3, sys, time
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from atomicads.scoring import ScoredRecord, classify_band
from atomicads.v3 import V3Preprocessor
from atomicads.v5 import apply_v5, gate_additions
from atomicads.data_loader import load_datasets
from atomicads.pipeline import validate_outputs, _records_to_diagnostics_df
from atomicads.matcher import TargetPrefixTrie
from atomicads.preprocessing import canonicalize_for_matching
from atomicads.recommendations import generate_recommendations, RecommendationItem
from atomicads.simulation import simulate_target_changes
from atomicads.evaluation import evaluate_scores_and_baselines, select_qualitative_examples, build_manual_annotation_template, compute_eda_summary


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
def read(p): return pd.read_csv(p,keep_default_na=False)
def dict_records(df):
    out=[]
    for row in df.to_dict("records"):
        args={}
        for f in fields(ScoredRecord):
            v=row[f.name]
            if f.name=="content_score":
                v=None if v=="" else int(float(v))
            elif f.type in (int,"int"): v=int(v)
            elif f.type in (float,"float"): v=float(v)
            elif f.type in (bool,"bool"): v=str(v).lower()=="true"
            else: v=str(v)
            args[f.name]=v
        out.append(ScoredRecord(**args))
    return out

def dist(records):
    return {name:sum(r.band==name for r in records) for name in ("relevant","review","irrelevant")}

def run(base, output, cache_path):
    start=time.perf_counter()
    data_dir=ROOT/"data/raw"
    settings=yaml.safe_load((ROOT/"config/settings.yaml").read_text())
    campaign=yaml.safe_load((ROOT/"config/campaign.yaml").read_text())
    pp=V3Preprocessor(campaign)
    dataset=load_datasets(data_dir)
    targets=dataset.targets.target.tolist()
    # V4 base integrity: exact required schemas and source/score alignment.
    v=validate_outputs(data_dir,base)
    if not v["passed"]: raise ValueError(v)
    manifest=json.loads((base/"evaluation/run_manifest.json").read_text())
    for name,h in manifest["input_hashes"].items():
        assert sha(data_dir/name)==h, f"Input hash mismatch: {name}"
    for name,h in manifest["output_hashes"].items():
        assert sha(base/name)==h, f"Base output hash mismatch: {name}"
    if not manifest["embedding_backend"].startswith("bge:"):
        raise ValueError("Expected an actual BGE-backed base, not fallback scores")
    base_paths=[base/"diagnostics/match_diagnostics.csv",base/"diagnostics/miss_diagnostics.csv"]
    input_hash={p.relative_to(ROOT).as_posix():sha(p) for p in data_dir.glob("*.csv")}
    baseline_hash={p.name:sha(p) for p in base_paths}
    cache_hash=sha(cache_path)
    con=sqlite3.connect(Path(cache_path).resolve().as_uri()+"?mode=ro",uri=True)
    cache={r[0]:(r[1] or "",r[2] or "",r[3] or "") for r in con.execute("SELECT original_url,crawl_status,title,extracted_text FROM crawl_cache")}
    con.close()
    output.mkdir(parents=True,exist_ok=False)
    diag=output/"diagnostics";diag.mkdir()
    ev=output/"evaluation";ev.mkdir()
    base_records={}; new_records={}; parsed_records={}; counts={}; decisions={}; compare=[]; matches_longest=[]
    trie=TargetPrefixTrie(targets)
    for log,df,path in zip(("match","miss"),(dataset.matches,dataset.misses),base_paths):
        d=read(path); required=read(base/f"scored_{log}es.csv")
        assert d.url.tolist()==df.url.tolist()==required.url.tolist()
        for col in ("score","scored_from","reason"):
            assert d[col].tolist()==required[col].tolist(),(log,col)
        assert d.sampled_count.tolist()==df.sampled_count.tolist()
        assert all(classify_band(int(s))==b for s,b in zip(d.score,d.band))
        old=dict_records(d); new=dict_records(d)
        base_records[log]=old; new_records[log]=new
        counts[log]=[int(x) for x in df.sampled_count]
        parsed_records[log]=[pp.parse(u) for u in df.url]
        for a,b,p,c in zip(old,new,parsed_records[log],counts[log]):
            status,title,body=cache.get(a.url,("","",""))
            if a.scored_from=="crawl":
                assert status=="ok" and body.strip(),f"Missing usable cache for {a.url}"
            else: title=body=""
            dec=apply_v5(b,p,title,body)
            decisions[b.url]=dec
            compare.append(dict(log=log,url=b.url,sampled_count=c,v4_score=a.score,v5_score=b.score,
                v4_band=a.band,v5_band=b.band,v4_geo=a.geo_status,v5_geo=b.geo_status,
                v4_reason=a.reason,v5_reason=b.reason,scored_from=b.scored_from,
                v4_url_score=a.url_score,v4_content_score=a.content_score,confidence=b.confidence,
                original_crawl_eligible=b.original_crawl_eligible,cache_status=status,
                rule=dec.rule,evidence=dec.evidence,purchase_intent=dec.intent,
                explicit_positive=dec.explicit_positive,needs_review=dec.needs_review,
                subject_geo=dec.subject_geo,cached_title=title))
    m,x=new_records["match"],new_records["miss"]
    bm,bx=base_records["match"],base_records["miss"]
    mc,xc=counts["match"],counts["miss"]
    matchresults=[trie.match(r.url) for r in m]
    matches_longest=[r.longest_target or "" for r in matchresults]
    all_targets=[r.all_targets for r in matchresults]
    assert all(trie.match(r.url).matched for r in m) and not any(trie.match(r.url).matched for r in x)
    recs=generate_recommendations(targets,m,mc,all_targets,x,xc,settings["recommendations"])
    candidates_before_gate=list(recs.recommendations)
    proposed,gate=gate_additions(recs,m,x,decisions)
    # Safety: no removal may lose any V5-predicted Relevant traffic; if a broad
    # removal has no accepted replacement, hold it instead. Repeat to convergence.
    while True:
        rem={canonicalize_for_matching(r.target) for r in proposed if r.action=="remove"}
        future=TargetPrefixTrie([t for t in targets if canonicalize_for_matching(t) not in rem]+[r.target for r in proposed if r.action=="add"])
        lost=[r.url for r in m if r.band=="relevant" and not future.match(r.url).matched]
        if not lost: break
        responsible=set()
        for u in lost:
            responsible.update(canonicalize_for_matching(t) for t in trie.match(u).all_targets)
        drop=[r for r in proposed if r.action=="remove" and canonicalize_for_matching(r.target) in responsible]
        if not drop: raise AssertionError("relevant loss not attributable to removal")
        for r in drop:
            gate.append(dict(target=r.target,action=r.action,level=r.level,score=r.score,sampled_count=r.sampled_count,status="hold",reason="would lose predicted Relevant matched traffic"))
        proposed=[r for r in proposed if r not in drop]
    # Adding a page covered by a reinstated target is redundant.
    retained=TargetPrefixTrie([t for t in targets if canonicalize_for_matching(t) not in {canonicalize_for_matching(r.target) for r in proposed if r.action=="remove"}])
    proposed=[r for r in proposed if not (r.action=="add" and retained.match(r.target).matched)]
    recs.recommendations=proposed
    rec_cols=["target","action","level","score","url_count","sampled_count","reason"]
    for log,rs,cs in (("match",m,mc),("miss",x,xc)):
        d=_records_to_diagnostics_df(rs,cs,matches_longest if log=="match" else None)
        for attr in ("rule","evidence","intent","explicit_positive","needs_review","subject_geo"):
            d["v5_"+attr]=[getattr(decisions[r.url],attr) for r in rs]
        d.to_csv(diag/f"{log}_diagnostics.csv",index=False)
        columns=["url","score","scored_from","reason"]+(["matched_target"] if log=="match" else [])
        d[columns].to_csv(output/f"scored_{log}es.csv",index=False)
    pd.DataFrame([asdict(r) for r in proposed],columns=list(RecommendationItem.__dataclass_fields__)).to_csv(diag/"recommendations_diagnostics.csv",index=False)
    pd.DataFrame([asdict(r) for r in proposed],columns=list(RecommendationItem.__dataclass_fields__))[rec_cols].to_csv(output/"recommendations.csv",index=False)
    pd.DataFrame(gate,columns=["target","action","level","score","sampled_count","status","reason"]).to_csv(diag/"recommendation_gate.csv",index=False)
    recs.target_audit_df.to_csv(diag/"target_audit.csv",index=False)
    recs.miss_candidates_df.to_csv(diag/"miss_candidates.csv",index=False)
    pd.DataFrame([asdict(r) for r in recs.low_support_reviews],columns=list(RecommendationItem.__dataclass_fields__)).to_csv(diag/"low_support_review.csv",index=False)
    rem={canonicalize_for_matching(r.target) for r in proposed if r.action=="remove"}
    new_targets=[t for t in targets if canonicalize_for_matching(t) not in rem]+[r.target for r in proposed if r.action=="add"]
    pd.DataFrame({"target":new_targets}).to_csv(diag/"proposed_target_list.csv",index=False)

    comp=pd.DataFrame(compare)
    comp.to_csv(diag/"v4_vs_v5_all_20000.csv",index=False)
    changed=comp[(comp.v4_score!=comp.v5_score)|(comp.v4_geo!=comp.v5_geo)]
    changed.to_csv(diag/"v4_vs_v5_changed.csv",index=False)
    borderline=comp[(comp.log=="miss")&comp.v4_score.between(65,69)].copy()
    borderline.to_csv(diag/"v4_borderline_all_35_recheck.csv",index=False)
    # Prioritize changed decisions, explicit new/home design cues, relevant additions,
    # and historically deferred crawl-eligible URLs. Don't pretend to verify them.
    queue=comp[(comp.log=="miss")&(
        (comp.v5_band=="relevant") |
        (comp.v5_band=="review") & (comp.explicit_positive | comp.v5_score.between(65,69)) |
        (comp.rule!="unchanged"))].copy()
    queue["priority"]=(queue.v5_band=="relevant").astype(int)*100+(queue.explicit_positive).astype(int)*30+(queue.v4_band!=queue.v5_band).astype(int)*20+queue.v5_score/10
    queue["suggested_action"]=queue.apply(lambda r: "check existing cached evidence" if r.scored_from=="crawl" else "verify page if permissible; never bypass robots/failed access",axis=1)
    queue.sort_values(["priority","sampled_count"],ascending=False).to_csv(diag/"priority_missed_verification.csv",index=False)
    deferred=comp[(comp.log=="miss") & comp.original_crawl_eligible & (comp.scored_from=="url")].copy()
    deferred["priority"]=(deferred.v5_band=="relevant").astype(int)*100+(deferred.explicit_positive).astype(int)*30+deferred.v5_score/10
    deferred.sort_values(["priority","sampled_count"],ascending=False).to_csv(diag/"deferred_crawl_priority.csv",index=False)
    # Recheck human annotations AFTER scoring, with no edits to the original file.
    annotation=ROOT/"evaluation/human_review_v3_100_labeled.csv"
    annotation_hash=sha(annotation)
    ann=read(annotation)
    joined=ann.merge(comp[["url","log","v4_score","v5_score","v4_band","v5_band","rule"]],on="url",how="left",validate="one_to_one")
    assert joined.v4_band.notna().all()
    labeled=joined.human_label.isin(["relevant","review","irrelevant"])
    for ver in ("v4","v5"):
        joined[ver+"_agree"]=joined.apply(lambda r: r[ver+"_band"]==r.human_label if r.human_label in ("relevant","review","irrelevant") else "",axis=1)
    joined.to_csv(ev/"historical_annotation_comparison.csv",index=False)
    # Prepare a FRESH blind sample excluding historical annotated rows. No model
    # predictions or labels in the reviewer-facing CSV. Private manifest preserves strata.
    eligible=comp[~comp.url.isin(ann.url)].copy()
    eligible["stratum"]=eligible.log+"_"+eligible.v5_band
    samples=[]
    for stratum,group in eligible.groupby("stratum"):
        size=min(len(group),30 if stratum.startswith("miss") else 20)
        sample=group.sample(n=size,random_state=42)
        samples.append(sample.assign(stratum_population=len(group),sample_size=size))
    blind=pd.concat(samples).sample(frac=1,random_state=43).reset_index(drop=True)
    blind["review_id"]=[f"V5BLIND-{i+1:03d}" for i in range(len(blind))]
    blind[["review_id","url"]].assign(human_label="",reviewer_rationale="").to_csv(ev/"fresh_blind_review.csv",index=False)
    blind[["review_id","url","stratum","stratum_population","sample_size","v4_band","v5_band"]].to_csv(ev/"fresh_blind_review_private_manifest.csv",index=False)
    assert sha(annotation)==annotation_hash
    # Recompute all simulation quantities, plus common-label counterfactual comparison.
    def old_rec_items():
        return [RecommendationItem(**{**row,"source_kind":"v4_saved"}) for row in read(base/"recommendations.csv").to_dict("records")]
    old_recs=old_rec_items()
    v4_sim=simulate_target_changes(targets,old_recs,bm,mc,bx,xc)
    v5_sim=simulate_target_changes(targets,proposed,m,mc,x,xc)
    old_on_v5=simulate_target_changes(targets,old_recs,m,mc,x,xc)
    new_on_v4=simulate_target_changes(targets,proposed,bm,mc,bx,xc)
    dump(ev/"simulation_summary.json",v5_sim)
    dump(ev/"simulation_common_labels.json",{"v4_recs_v4_labels":v4_sim,"v5_recs_v5_labels":v5_sim,"v4_recs_v5_labels":old_on_v5,"v5_recs_v4_labels":new_on_v4,"note":"All are predicted counterfactuals, not observed outcomes."})
    dump(ev/"eval_summary.json",evaluate_scores_and_baselines(m,mc,x,xc))
    dump(ev/"eda_summary.json",compute_eda_summary(targets,parsed_records["match"],mc,all_targets,parsed_records["miss"],xc,dataset.validation_summary))
    dump(ev/"realtor_deep_dive.json",recs.realtor_summary)
    dump(ev/"qualitative_examples.json",select_qualitative_examples(m,x))
    dump(ev/"crawl_stats.json",{
        "mode":"saved base crawl provenance; no crawl delegated to V5",
        "base_crawl_stats":manifest.get("crawl_stats",{}),
        "new_network_requests":0,"new_crawls":0,
        "records_with_verified_cached_content":sum(r.scored_from=="crawl" for r in m+x),
        "historically_deferred_missed":len(deferred)
    })
    old_set={(r.action,r.target) for r in old_recs};new_set={(r.action,r.target) for r in proposed}
    rec_diff=[]
    for group,rs in (("v4",old_recs),("v5",proposed)):
        for r in rs: rec_diff.append(dict(version=group,status="retained" if (r.action,r.target) in old_set&new_set else "removed_from_proposals" if group=="v4" else "new_proposal",**asdict(r)))
    pd.DataFrame(rec_diff).to_csv(ev/"recommendation_comparison.csv",index=False)
    validation=validate_outputs(data_dir,output); dump(ev/"output_validation.json",validation)
    assert validation["passed"],validation
    assert sha(cache_path)==cache_hash
    assert all(sha(ROOT/p)==h for p,h in input_hash.items())
    assert all(sha(p)==baseline_hash[p.name] for p in base_paths)
    hist={}
    for ver in ("v4","v5"):
        hist[ver]={}
        for log in ("overall","match","miss"):
            sub=joined[labeled & (joined.log==log)] if log!="overall" else joined[labeled]
            n=len(sub);correct=int((sub[ver+"_band"]==sub.human_label).sum())
            hist[ver][log]={"n":n,"correct":correct,"agreement":round(correct/n,6) if n else None}
        hist[ver]["confusion_matrix"]=pd.crosstab(joined.loc[labeled,"human_label"],joined.loc[labeled,ver+"_band"]).to_dict(orient="index")
    summary={
        "mode":"V5 deterministic policy replay of BGE-backed base scores; no new embeddings or live crawling",
        "base_backend":manifest["embedding_backend"],"urls":len(comp),
        "score_changes":int((comp.v4_score!=comp.v5_score).sum()),
        "band_changes":int((comp.v4_band!=comp.v5_band).sum()),
        "geo_changes":int((comp.v4_geo!=comp.v5_geo).sum()),
        "transitions":comp.groupby(["log","v4_band","v5_band"]).size().rename("n").reset_index().to_dict("records"),
        "changed_rule_counts":dict(Counter(changed.rule)),
        "rule_counts":dict(Counter(comp.rule)),
        "distributions":{log:{"v4":dist(base_records[log]),"v5":dist(new_records[log])} for log in ("match","miss")},
        "intent_counts":dict(Counter(comp.purchase_intent)),
        "realtor_unknown_new_status":int(((comp.purchase_intent=="residential_listing_new_status_unknown")&(comp.log=="match")).sum()),
        "v4_recommendations":dict(Counter(r.action for r in old_recs)),
        "v5_before_gate":dict(Counter(r.action for r in candidates_before_gate)),
        "v5_recommendations":dict(Counter(r.action for r in proposed)),
        "gate_status_counts":dict(Counter(r["status"] for r in gate)),
        "new_recommendations":len(new_set-old_set),"withdrawn_recommendations":len(old_set-new_set),
        "historical_annotation_sha256":annotation_hash,
        "historical_annotation_comparison":hist,
        "historical_labels":int(labeled.sum()),"historical_skipped":int((~labeled).sum()),
        "historical_note":"Reused V3 development labels. Agreement is not independent V5 accuracy or missed-relevant recall.",
        "new_disagreements":int(((joined.v4_agree==True)&(joined.v5_agree==False)&labeled).sum()),
        "resolved_disagreements":int(((joined.v4_agree==False)&(joined.v5_agree==True)&labeled).sum()),
        "blind_sample_size":len(blind),"blind_review_status":"unlabeled; no independent V5 ground truth",
        "simulations":{"v4":v4_sim,"v5":v5_sim,"v4_recommendations_under_v5_labels":old_on_v5,"v5_recommendations_under_v4_labels":new_on_v4},
        "validation":validation,"elapsed_seconds":round(time.perf_counter()-start,2)
    }
    dump(ev/"v4_vs_v5_summary.json",summary)
    dump(ev/"run_manifest.json",{"version":"V5 policy replay","base_manifest_sha256":sha(base/"evaluation/run_manifest.json"),"base_diagnostics_sha256":baseline_hash,"base_backend":manifest["embedding_backend"],"new_embedding_inference":False,"new_network_requests":0,"input_hashes":input_hash,"annotation_sha256":annotation_hash,"cache_sha256":cache_hash,"source_hashes":{p.name:sha(p) for p in (ROOT/"src/atomicads").glob("*.py")},"config_hashes":{p.name:sha(p) for p in (ROOT/"config").glob("*.yaml")},"evaluation_annotation_hashes":{p.name:sha(p) for p in (ROOT/"evaluation").glob("*140_original.csv")} | {p.name:sha(p) for p in (ROOT/"evaluation").glob("*Audit_Corrected.csv")},"entrypoint_sha256":sha(Path(__file__)),"output_hashes":{p.relative_to(output).as_posix():sha(p) for p in output.rglob("*") if p.is_file()}})
    print(json.dumps({k:summary[k] for k in ("urls","mode","score_changes","band_changes","geo_changes","changed_rule_counts","distributions","v4_recommendations","v5_recommendations","gate_status_counts","historical_annotation_comparison","validation")},indent=2))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir",type=Path,default=ROOT/"outputs_v5_fresh_base",help="complete BGE-backed V4 output directory")
    p.add_argument("--output-dir",type=Path,default=ROOT/"outputs_v5_reproduced",help="new directory, must not already exist")
    p.add_argument("--cache",type=Path,default=ROOT/"cache/crawl_cache_v5_fresh.sqlite",help="matching cache (read only)")
    args=p.parse_args()
    out=args.output_dir.resolve();base=args.base_dir.resolve()
    if out==base or base in out.parents or out in base.parents or out.exists():
        p.error("choose a new, separate output directory")
    run(base,out,args.cache.resolve())
if __name__=="__main__": main()
