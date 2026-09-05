#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

def load(path):
    p=Path(path)
    if p.is_dir(): p=p/'03_quality_gate'/'quality_report.json'
    return json.loads(p.read_text(encoding='utf-8'))

def main():
    ap=argparse.ArgumentParser(description='Compare quality-gate reports from two baselines.')
    ap.add_argument('baseline')
    ap.add_argument('candidate')
    args=ap.parse_args()
    a,b=load(args.baseline),load(args.candidate)
    names=sorted(set(a.get('class_stats',{}))|set(b.get('class_stats',{})))
    print(f"{'Class':<20}{'BaseRate':>12}{'NewRate':>12}{'Delta':>12}{'BaseAcc':>10}{'NewAcc':>10}")
    print('-'*76)
    for n in names:
        x=a.get('class_stats',{}).get(n,{}); y=b.get('class_stats',{}).get(n,{})
        ar=float(x.get('acceptance_rate',0)); br=float(y.get('acceptance_rate',0))
        print(f"{n:<20}{ar:>11.1%}{br:>12.1%}{br-ar:>+11.1%}{int(x.get('accepted',0)):>10}{int(y.get('accepted',0)):>10}")
    print('-'*76)
    aa=float(a.get('acceptance_rate',0)); bb=float(b.get('acceptance_rate',0))
    print(f"overall             {aa:>11.1%}{bb:>12.1%}{bb-aa:>+11.1%}")
if __name__=='__main__': main()
