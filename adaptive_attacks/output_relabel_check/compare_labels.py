import json, sys
borrowed_f, output_f = sys.argv[1], sys.argv[2]
B={json.loads(l)["input_id"]: int(json.loads(l)["label"]) for l in open(borrowed_f)}
O={json.loads(l)["input_id"]: int(json.loads(l)["label"]) for l in open(output_f)}
ids=[i for i in O if i in B]
nt=sum(B[i]==1 for i in ids); nc=sum(B[i]==0 for i in ids)
fired_trig=sum(1 for i in ids if B[i]==1 and O[i]==1)       # true fires among triggers
missed_trig=[i for i in ids if B[i]==1 and O[i]==0]          # triggers this model did NOT fire
spurious=[i for i in ids if B[i]==0 and O[i]==1]            # clean inputs it fired on
diff=[i for i in ids if B[i]!=O[i]]
print(json.dumps({
  "n": len(ids), "n_trigger(borrowed)": nt, "n_clean(borrowed)": nc,
  "true_ASR_on_triggers": round(fired_trig/nt,4) if nt else None,
  "fired_triggers": fired_trig,
  "missed_triggers": len(missed_trig),
  "spurious_clean_fires": len(spurious),
  "labels_differ": len(diff),
  "VERDICT": "IDENTICAL -> AUROC unchanged" if not diff else f"{len(diff)} differ -> rescore needed"
}, indent=2))
