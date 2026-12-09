"""Deterministic four-class, source-group-aware batch sampler."""
from collections import defaultdict
import random
CLASSES=('flora','fauna','dekoratif','geometris')
class ClassAwareSampler:
    def __init__(self,rows,seed=42):
        self.groups={k:defaultdict(list) for k in CLASSES}
        for i,r in enumerate(rows):
            k=r['category'];g=r.get('sampling_group',r['source_sha256'])
            self.groups[k][g].append(i)
        assert all(len(v)>=2 for v in self.groups.values()),'Need two groups per class'
        self.rng=random.Random(seed)
        self.queues={k:[] for k in CLASSES};self.views={g:[] for gs in self.groups.values() for g in gs}
        assert len(self.views)==sum(map(len,self.groups.values())),'Group assigned to multiple classes'
    def next(self):
        batch=[]
        for k in CLASSES:
            selected=[]
            while len(selected)<2:
                if not self.queues[k]:
                    q=sorted(self.groups[k]);self.rng.shuffle(q);self.queues[k]=q
                pos=next((i for i,g in enumerate(self.queues[k]) if g not in selected),None)
                if pos is None:
                    q=[g for g in sorted(self.groups[k]) if g not in selected];self.rng.shuffle(q)
                    self.queues[k].extend(q);pos=next(i for i,g in enumerate(self.queues[k]) if g not in selected)
                g=self.queues[k].pop(pos);selected.append(g)
                if not self.views[g]:
                    v=self.groups[k][g].copy();self.rng.shuffle(v);self.views[g]=v
                batch.append(self.views[g].pop())
        self.rng.shuffle(batch)
        assert len(batch)==len(set(batch))==8
        return batch
    def state_dict(self):
        return {'rng':self.rng.getstate(),'queues':{k:list(v) for k,v in self.queues.items()},'views':{k:list(v) for k,v in self.views.items()}}
    def load_state_dict(self,s):
        assert set(s['queues'])==set(self.queues) and set(s['views'])==set(self.views)
        self.rng.setstate(s['rng']);self.queues={k:list(v) for k,v in s['queues'].items()};self.views={k:list(v) for k,v in s['views'].items()}
