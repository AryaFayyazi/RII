import json, re, collections
R='/path/to/results/rii/'; U='g:ci30d4+frz+csk4:80:src:q'
D={c['id']:c for c in json.load(open('/path/to/data/upd/fcfresh/fcsynth.json'))['contexts']}
norm=lambda s: re.sub(r'[^a-z0-9 ]','',s.lower()).strip()
for m in ['q7','m7']:
    rows=[r for f in [f'K_syn_{m}_a',f'K_syn_{m}_b'] for r in json.load(open(R+f+'.json'))['rows']]
    by={}
    for r in rows: by.setdefault((r['ctx'],r['i']),{})[r['arm']]=r
    cnt=collections.Counter(); cntb=collections.Counter()
    for k,v in by.items():
        b,u=v.get('base'),v.get(U)
        if not b or not u or b['conflict']: continue
        facts=D[k[0]]['facts']
        caps=[w for w in re.findall(r'\b[A-Z][a-z]{3,}\b',b['q'])][-2:]  # fictional subject (last two capitalized words)
        def where(pred):
            p=norm(pred.split('\n')[0])
            if not p: return 'blank'
            hit=[f for f in facts if p and p in norm(f)]
            if not hit: return 'not-in-context'
            return 'same-subject fact' if any(all(c in f for c in caps) for f in hit) else 'other-subject fact'
        if b['ok'] and not u['ok']: cnt[where(u['pred'])]+=1
        if not b['ok']: cntb[where(b['pred'])]+=1
    print(m,'U breaks (base ok, U wrong):',dict(cnt),' | base errors:',dict(cntb))
import random
STOP=set('what which who whom whose where when does did is was the of in a an by for to with name and are'.split())
def relw(q): return {w for w in re.findall(r'\b[a-z]{3,}\b',q) if w not in STOP}
print('--- relation overlap of intruding other-subject facts (vs random fact baseline)')
rng=random.Random(0)
for m in ['q7','m7']:
    rows=[r for f in [f'K_syn_{m}_a',f'K_syn_{m}_b'] for r in json.load(open(R+f+'.json'))['rows']]
    by={}
    for r in rows: by.setdefault((r['ctx'],r['i']),{})[r['arm']]=r
    same=tot=rs=0
    for k,v in by.items():
        b,u=v.get('base'),v.get(U)
        if not b or not u or b['conflict'] or not (b['ok'] and not u['ok']): continue
        facts=D[k[0]]['facts']; p=norm(u['pred'].split('\n')[0]); caps=re.findall(r'\b[A-Z][a-z]{3,}\b',b['q'])[-2:]
        hit=[f for f in facts if p and p in norm(f) and not all(c in f for c in caps)]
        if not hit: continue
        W=relw(b['q']); j=lambda f: len(W & relw(f.lower()))/max(len(W),1)
        tot+=1; same+= max(j(f) for f in hit)>=0.5; rs+= j(rng.choice(facts))>=0.5
    print(m, f'intruder shares relation words: {same}/{tot} = {same/max(tot,1):.2f}; random fact: {rs/max(tot,1):.2f}')
