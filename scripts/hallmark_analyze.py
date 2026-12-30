import json, random, collections
R='/path/to/results/rii/'
U='g:ci30d4+frz+csk4:80:src:q'; U2='g:ci30d4+frz:80:src:q'
sets={'Q7 FCv3':['I_ff_q7_a','I_ff_q7_b','I_ff_q7_c'],'M7 FCv3':['I_ff_m7'],'L8 FCv3':['I_ff_l8'],'Q14 FCv3':['I_ff_q14'],
      'Q7 synth':['K_syn_q7_a','K_syn_q7_b'],'M7 synth':['K_syn_m7_a','K_syn_m7_b']}
def cat(r): return 'C' if r['ok'] else ('O' if r['old'] else 'X')
def ci(k,n,B=4000):
    if n==0: return (float('nan'),)*2
    xs=[1]*k+[0]*(n-k); rng=random.Random(0); m=sorted(sum(rng.choice(xs) for _ in range(n))/n for _ in range(B))
    return m[int(.025*B)],m[int(.975*B)]
for name,fs in sets.items():
    rows=[r for f in fs for r in json.load(open(R+f+'.json'))['rows']]
    arm=U if any(r['arm']==U for r in rows) else U2
    by={}
    for r in rows: by.setdefault((r['ctx'],r['i'],'C' if r['conflict'] else 'R' if r['rm'] else 'S'),{})[r['arm']]=r
    T=collections.Counter(); Ts=collections.Counter(); emp=collections.Counter()
    for k,v in by.items():
        if 'base' not in v or arm not in v: continue
        b,u=v['base'],v[arm]
        if k[2]=='C': T[(cat(b),cat(u))]+=1
        else:
            Ts[(b['ok'],u['ok'])]+=1
            if b['ok'] and not u['ok']: emp['blank' if not u['pred'].strip() or 'not' in u['pred'].lower()[:40] or 'unknown' in u['pred'].lower() else 'value']+=1
    print(f'== {name} ({arm.split(":")[1]})')
    for a in 'OX':
        n=sum(T[(a,c)] for c in 'COX'); k=T[(a,'C')]
        lo,hi=ci(k,n); print(f'  conflict base={a}: n={n:4d} fixed by U {k/n if n else 0:.3f} [{lo:.3f},{hi:.3f}]  -> still old {T[(a,"O")]/max(n,1):.3f}')
    n=sum(T[('C',c)] for c in 'COX'); print(f'  conflict base correct: n={n} broken {1-T[("C","C")]/max(n,1):.3f} (to old {T[("C","O")]/max(n,1):.3f})')
    n=Ts[(True,True)]+Ts[(True,False)]; print(f'  static/rm base correct: n={n} broken {Ts[(True,False)]/max(n,1):.3f}; broken preds {dict(emp)}; base-wrong fixed {Ts[(False,True)]}/{Ts[(False,True)]+Ts[(False,False)]}')
