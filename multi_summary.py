import csv,json,statistics
from pathlib import Path
root=Path('multi')
def groups(name):
    items={}
    for row in csv.DictReader((root/name).open()):items.setdefault(row['arm'],[]).append(row)
    return items
def avg(rows,k):return statistics.mean(float(r[k]) for r in rows)
p=groups('probes.csv')
b=groups('boundaries.csv')
assert len(b)==len(p)==14 and all(len(r)==6 for r in list(p.values())+list(b.values()))
mass=[json.loads((root/f'{seed}-overlap.json').read_text()) for seed in [17,29,43]]
lines=['# Representation and boundary diagnostics','','The shared vocabulary has 101,316 literal strings and 101,311 after special-token exclusion. Its mean teacher mass is '+f"{100*statistics.mean(r['coverage'] for r in mass):.2f}%"+' on sampled exact training boundaries, averaged over three seeds. Test coverage below is a separate count over eligible character endpoints.','','| Locale | Shared boundary % | Shared training mass % | Aligned span examples |','|---|---:|---:|---:|']
for k,(row,v) in enumerate(zip(b['baseline'],p['baseline'])):
    n=int(row['exact_total'])
    m=int(row['unmatched_total'])
    lines.append(f"| {row['locale']} | {100*n/(n+m):.2f} | {100*statistics.mean(r['mass_by_locale'][k] for r in mass):.2f} | {v['eligible_utterances']} |")
lines+=['','## Seed 17 only','','Percentages are language macro averages. Exact and unmatched columns concern student next-token accuracy at shared and unshared boundaries. The final two columns come from supervised linear probes on frozen decoder features. F1 requires exact boundaries and ignores slot type. Models were replayed from saved weights and checked against the complete original test records.','','| Arm | Exact | Unmatched | Slot F1 | Intent accuracy |','|---|---:|---:|---:|---:|']
for a,r in p.items():
    lines.append(f"| {a} | {avg(b[a],'exact_pct'):.2f} | {avg(b[a],'unmatched_pct'):.2f} | {avg(r,'untyped_span_f1')*100:.2f} | {avg(r,'intent_accuracy')*100:.2f} |")
lines+=['',f"Gemma with the fitted student-space readout scores {avg(b['baseline'],'teacher_readout_exact_pct'):.2f}% on shared endpoints. This uses teacher features at inference and is not a deployed student score.",'','These probes are exploratory. No seed-averaged entity or intent ranking can be inferred from them. The MASSIVE slot annotation task differs from general named entity recognition.']
(root/'diagnostics.md').write_text('\n'.join(lines)+'\n')
