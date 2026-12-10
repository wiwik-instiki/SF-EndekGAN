"""Coordinator import: validate reviewer CSVs, preserve raw files, stage only.
Never writes production labels, training manifests, or official split."""
from pathlib import Path
import csv,json,hashlib,shutil,argparse,re,datetime,itertools,math
A=Path(__file__).resolve().parents[1];R=A.parent;P=R/'07_PILOT_TRAINING'
M=P/'ASSA_CONTOUR_TOPOLOGY_20261210/EXPERT_REVIEW_PRIVATE';L=P/'SOURCE_LINEAGE_AUDIT_20261210/EXPERT_PAIR_REVIEW_PRIVATE'
MH='review_id,reviewer_id,motif_class,primary_shape,secondary_shape,contour_closed,topology_holes,branching,layout_orientation,repeat_pattern,symmetry,confidence,ambiguous,notes,review_status'.split(',')
PH='pair_id,reviewer_id,decision,confidence_1_5,evidence,review_status'.split(',')
opts={'motif_class':'flora fauna dekoratif geometris mixed uncertain','contour_closed':'yes no uncertain','topology_holes':'none few many uncertain','branching':'none few many uncertain','layout_orientation':'horizontal vertical diagonal grid mixed unspecified','repeat_pattern':'regular irregular uncertain','symmetry':'mirror rotational none uncertain','confidence':'1 2 3 4 5','ambiguous':'yes no','decision':'SAME_PHYSICAL_TEXTILE SAME_DESIGN_DIFFERENT_OR_UNKNOWN_TEXTILE RELATED_MOTIF_NOT_SAME_DESIGN DIFFERENT_DESIGN UNCERTAIN','confidence_1_5':'1 2 3 4 5'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,headers,expected):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:
  rd=csv.DictReader(f)
  if rd.fieldnames!=headers:raise ValueError('Header CSV tidak cocok: '+str(p))
  rows=list(rd)
 if len(rows)!=len(expected) or {r[headers[0]] for r in rows}!=set(expected):raise ValueError('ID hilang, berlebih, atau duplikat')
 if any(None in r or any(v is None or len(v)>4001 for v in r.values()) for r in rows):raise ValueError('Kolom/baris CSV tidak valid')
 rev={r['reviewer_id'] for r in rows}
 if len(rev)!=1 or not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',next(iter(rev))):raise ValueError('ID reviewer tidak konsisten')
 for r in rows:
  if r['review_status'] not in ('PENDING','VERIFIED'):raise ValueError('Status salah')
  if r['review_status']=='VERIFIED':
   for k in headers:
    if k in ('notes','secondary_shape'):continue
    if not r[k].strip() or (k in opts and r[k] not in opts[k].split()):raise ValueError('Baris belum valid: '+r[headers[0]]+' '+k)
 return next(iter(rev)),rows
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def expected_keys():
 b=json.loads((A/'BUILD_RECEIPT.json').read_text())
 if sha(M/'DRAFT_REFERENCE_KEY_PRIVATE.csv')!=b['input_key_hashes']['morphology'] or sha(L/'PAIR_KEY_PRIVATE.csv')!=b['input_key_hashes']['pairs']:raise ValueError('Kunci pemetaan berubah dari paket yang dibagikan; hentikan import')
 return b
def validate(mp,pp):
 b=expected_keys();a,m=load(mp,MH,[f'E{i:04d}' for i in range(1,333)]);c,p=load(pp,PH,[f'L{i:04d}' for i in range(1,5)])
 if a!=c:raise ValueError('ID reviewer berbeda antardua CSV')
 return b,a,m,p
def kappa(a,b):
 n=len(a)
 if n==0:return {'n':0,'agreement':None,'kappa':None}
 cats=set(a+b);po=sum(x==y for x,y in zip(a,b))/n;pe=sum(a.count(k)*b.count(k) for k in cats)/(n*n)
 return {'n':n,'agreement':po,'kappa':(po-pe)/(1-pe) if pe<1 else None}
def agreements(root):
 # Only compare reviewer-declared VERIFIED records from latest staged submission per ID.
 dirs={}
 for f in sorted(root.glob('*/IMPORT_RECEIPT.json')):
  q=json.loads(f.read_text());rid=q['reviewer_id']
  if rid not in dirs or q['staged_at']>dirs[rid][0]:dirs[rid]=(q['staged_at'],f.parent)
 out=[]
 for a,b in itertools.combinations(sorted(dirs),2):
  rec={'reviewers':[a,b],'fields':{}}
  for name,hs,fields,keys in [('morphology.csv',MH,['motif_class','contour_closed','topology_holes','branching','layout_orientation','repeat_pattern','symmetry','ambiguous'],[f'E{i:04d}' for i in range(1,333)]),('pairs.csv',PH,['decision'],[f'L{i:04d}' for i in range(1,5)])]:
   x={q[hs[0]]:q for q in load(dirs[a][1]/name,hs,keys)[1] if q['review_status']=='VERIFIED'}
   y={q[hs[0]]:q for q in load(dirs[b][1]/name,hs,keys)[1] if q['review_status']=='VERIFIED'}
   same=sorted(set(x)&set(y))
   for field in fields:rec['fields'][field]=kappa([x[i][field] for i in same],[y[i][field] for i in same])
  out.append(rec)
 return {'status':'PROVISIONAL_REVIEWER_DECLARATIONS_ONLY','reviewer_ids':sorted(dirs),'pairwise_agreement':out,'limitations':'Identity, expertise, independence and provenance must be verified by coordinator. Kappa may be undefined for constant labels. No final label or design grouping automatically accepted.'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--morph',type=Path,required=True);p.add_argument('--pairs',type=Path,required=True);p.add_argument('--validate-only',action='store_true');args=p.parse_args()
 b,rid,m,pairs=validate(args.morph,args.pairs)
 q={'status':'VALIDATED_CSV_FORMAT_NOT_EXPERT_ADJUDICATED','dataset_id':b['dataset_id'],'reviewer_id':rid,'morphology_confirmed':sum(x['review_status']=='VERIFIED' for x in m),'pairs_confirmed':sum(x['review_status']=='VERIFIED' for x in pairs),'morphology_rows':332,'pair_rows':4,'morphology_sha256':sha(args.morph),'pairs_sha256':sha(args.pairs),'staged_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'production_labels_changed':False,'identity_verified_by_coordinator':False}
 if not args.validate_only:
  inbox=A/'REVIEW_INBOX_PRIVATE';inbox.mkdir(exist_ok=True);tag=rid+'_'+hashlib.sha256((q['morphology_sha256']+q['pairs_sha256']).encode()).hexdigest()[:12];dest=inbox/tag
  if not dest.exists():
   dest.mkdir();shutil.copy2(args.morph,dest/'morphology.csv');shutil.copy2(args.pairs,dest/'pairs.csv');put(dest/'IMPORT_RECEIPT.json',q)
  else:
   if sha(dest/'morphology.csv')!=q['morphology_sha256'] or sha(dest/'pairs.csv')!=q['pairs_sha256']:raise ValueError('Konflik inbox')
  put(inbox/'PAIRWISE_AGREEMENT.json',agreements(inbox));q['staged_folder']=str(dest)
 print(json.dumps(q,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
