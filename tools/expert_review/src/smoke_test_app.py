"""Chrome headless interaction smoke test using real packaged data, disposable profile."""
from pathlib import Path
import tempfile,subprocess,os,re,json,csv,sys,hashlib
A=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent))
from import_reviewer_csv import validate,MH,PH,kappa
html=(A/'PRIVATE_DISTRIBUTION/Endek_Expert_Review.html').read_text(encoding='utf-8')
script=r"""<script>
try{
const check=(ok,msg)=>{if(!ok)throw Error(msg)};
check(data.morph.length===332&&data.pairs.length===4,'counts');
check(data.morph.concat(data.pairs).every(x=>Object.keys(x).sort().join(',')==='id,images'),'blind data');
$('reviewer').value='SMOKE-A';$('start').click();
check(!$('workspace').classList.contains('hidden'),'login');
$('confirm').click();check($('error').textContent.length>0,'required validation');
for(const [k,l,kind] of morphFields){let f=$('f_'+k);f.value=Array.isArray(kind)?kind[0][0]:'Smoke sample';f.dispatchEvent(new Event('input'));}
$('attest').checked=true;$('confirm').click();
check(state.morph.E0001.review_status==='VERIFIED'&&index===1,'confirmation/navigation');
$('prev').click();$('f_primary_shape').value='Edited';$('f_primary_shape').dispatchEvent(new Event('input'));check(state.morph.E0001.review_status==='PENDING','edit revokes');
$('attest').checked=true;$('confirm').click();
$('tabPairs').click();check($('picture').querySelectorAll('img').length===2,'pair rendering');
for(const [k,l,kind] of pairFields){let f=$('f_'+k);f.value=Array.isArray(kind)?kind[1]?.[0]||kind[0][0]:'Synthetic evidence';f.dispatchEvent(new Event('input'))}
$('attest').checked=true;$('confirm').click();check(state.pairs.L0001.review_status==='VERIFIED','pair confirmation');
const saved=JSON.parse(JSON.stringify(state)),m=csv('morph'),p=csv('pairs');
check(m.includes('"E0001","SMOKE-A"')&&p.includes('"L0001","SMOKE-A"'),'CSV headers/IDs');
$('switchBtn').click();$('reviewer').value='SMOKE-B';$('start').click();check(Object.keys(state.morph).length===0,'reviewer separation');
$('switchBtn').click();$('reviewer').value='SMOKE-A';$('start').click();check(storageOK&&state.morph.E0001.review_status==='VERIFIED'&&state.pairs.L0001.review_status==='VERIFIED','browser persistence');
check(sanitizeBackup(saved,'SMOKE-A').morph.E0001.review_status==='VERIFIED','backup restore validation');
check(safeCSV('=1+1').startsWith('"\''),'CSV formula escape');
let marker=document.createElement('pre');marker.id='smoke-result';marker.textContent='PASS';document.body.append(marker);
let a=document.createElement('textarea');a.id='smoke-morph';a.textContent=m;document.body.append(a);
let b=document.createElement('textarea');b.id='smoke-pair';b.textContent=p;document.body.append(b);
}catch(e){let marker=document.createElement('pre');marker.id='smoke-result';marker.textContent='FAIL:'+e.message;document.body.append(marker)}
</script>"""
from html import unescape
chrome=Path(os.environ['ProgramFiles'])/'Google/Chrome/Application/chrome.exe'
assert chrome.exists()
with tempfile.TemporaryDirectory(prefix='endek_review_smoke_') as tmp:
 t=Path(tmp);f=t/'smoke.html';f.write_text(html.replace('</body>',script+'</body>'),encoding='utf-8')
 with (t/'dom.txt').open('wb') as out,(t/'stderr.txt').open('wb') as err:
  subprocess.run([str(chrome),'--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run','--no-default-browser-check','--user-data-dir='+str(t/'profile'),'--virtual-time-budget=5000','--dump-dom',f.as_uri()],stdout=out,stderr=err,timeout=55,check=True)
 dom=(t/'dom.txt').read_text(encoding='utf-8',errors='replace');result=re.search(r'<pre id="smoke-result">(.*?)</pre>',dom,re.S);assert result and result.group(1)=='PASS',str(result.group(1) if result else 'no smoke marker')
 for tag,n in [('smoke-morph','m.csv'),('smoke-pair','p.csv')]:
  s=re.search('<textarea id="'+tag+'">(.*?)</textarea>',dom,re.S);assert s
  (t/n).write_text(unescape(s.group(1)),encoding='utf-8')
 b,rid,m,p=validate(t/'m.csv',t/'p.csv');assert rid=='SMOKE-A' and sum(q['review_status']=='VERIFIED' for q in m)==1 and sum(q['review_status']=='VERIFIED' for q in p)==1
 assert kappa(['x','y'],['x','y'])['kappa']==1
receipt={'status':'PASS_CHROME_HEADLESS_AND_CSV_SCHEMA','real_images_embedded':340,'checks':['login','required fields','confirm and navigation','edit resets confirmation','pair display and confirm','CSV serializes and passes coordinator validator','reviewer isolation','localStorage persistence','backup validation','CSV formula mitigation','agreement calculation'],'limitations':'Headless Chrome interaction smoke test; no actual expert responses, no manual visual/usability review, no real download dialog or cross-device testing. Temporary profile and synthetic CSV discarded. No production labels or split changed.'}
(A/'SMOKE_TEST_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2))
