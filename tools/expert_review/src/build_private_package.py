"""Build an offline blind reviewer package from existing SF-EndekGAN private keys.
No training, label modification, test data, or network calls."""
from pathlib import Path
import csv,json,hashlib,base64,io,zipfile,os
from PIL import Image,ImageOps
R=Path(__file__).resolve().parents[2];A=Path(__file__).resolve().parents[1]
P=R/'07_PILOT_TRAINING';M=P/'ASSA_CONTOUR_TOPOLOGY_20261210/EXPERT_REVIEW_PRIVATE';L=P/'SOURCE_LINEAGE_AUDIT_20261210/EXPERT_PAIR_REVIEW_PRIVATE'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def img(path,digest):
 p=(R/path).resolve();assert p.is_relative_to(R.resolve()) and sha(p)==digest
 with Image.open(p) as original:
  a=ImageOps.exif_transpose(original).convert('RGB');a.thumbnail((1200,1200),Image.Resampling.LANCZOS)
  b=io.BytesIO();a.save(b,format='JPEG',quality=90,optimize=True)
 return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode('ascii')
m=rows(M/'DRAFT_REFERENCE_KEY_PRIVATE.csv');l=rows(L/'PAIR_KEY_PRIVATE.csv')
assert len(m)==332 and len(l)==4 and [x['review_id'] for x in m]==[f'E{i:04d}' for i in range(1,333)] and [x['pair_id'] for x in l]==[f'L{i:04d}' for i in range(1,5)]
assert all(q['split'] in ('train','development') for q in m)
# Review package includes development photographs already designated for annotation; never official test.
for key,folder in [('review_id',M),('pair_id',L)]:
 t=rows(folder/('REVIEWER_BLIND_TEMPLATE.csv' if key=='review_id' else 'PAIR_REVIEW_TEMPLATE.csv'))
 assert [q[key] for q in t]==[q[key] for q in (m if key=='review_id' else l)]
mid=sha(M/'DRAFT_REFERENCE_KEY_PRIVATE.csv');lid=sha(L/'PAIR_KEY_PRIVATE.csv')
dataset_id=hashlib.sha256(('SF-ENDek-review-v1:'+mid+':'+lid).encode()).hexdigest()[:20]
data={'dataset_id':dataset_id,'morph':[{'id':q['review_id'],'images':[img(q['image_path'],q['source_sha256'])]} for q in m],'pairs':[{'id':q['pair_id'],'images':[img(q['source_a_path'],q['source_a_sha256']),img(q['source_b_path'],q['source_b_sha256'])]} for q in l]}
assert all(set(x)=={'id','images'} for x in data['morph']+data['pairs'])
template=(A/'src/review_app.template.html').read_text(encoding='utf-8-sig');assert template.count('__DATASET__')==1
out=A/'PRIVATE_DISTRIBUTION';out.mkdir(exist_ok=True)
html=out/'Endek_Expert_Review.html';html.write_text(template.replace('__DATASET__',json.dumps(data,separators=(',',':'))),encoding='utf-8')
guide="""PANDUAN PAKAR ENDEK
1. Ekstrak ZIP ke folder privat. Buka Endek_Expert_Review.html di Chrome/Edge/Firefox.
2. Masukkan ID yang diberikan koordinator, misalnya PAKAR-01. Gunakan perangkat/profil browser berbeda untuk setiap pakar. ID bukan kata sandi.
3. Pilih tab Morfologi & layout atau Adjudikasi. Klik gambar untuk memperbesar. Isi pilihan dan deskripsi berdasarkan pengamatan Anda, bukan tebakan. Pilih tidak pasti jika ragu.
4. Centang pernyataan independen lalu Konfirmasi & lanjut. Perubahan pada isian yang dikonfirmasi mengembalikan status ke PENDING. Draft otomatis disimpan jika browser mendukung penyimpanan lokal.
5. Setiap selesai sesi, unduh Backup JSON; pulihkan melalui tombol Pulihkan JSON bila pindah browser/perangkat atau progress hilang. Simpan backup secara privat.
6. Unduh CSV morfologi dan CSV pasangan. Kirim kedua CSV serta backup JSON kepada koordinator. CSV mencakup semua ID, termasuk item PENDING; hanya baris VERIFIED yang telah dikonfirmasi sendiri.
7. Untuk pasangan: SAME_PHYSICAL_TEXTILE memerlukan bukti provenance, bukan kemiripan visual saja. SAME_DESIGN_DIFFERENT_OR_UNKNOWN_TEXTILE digunakan bila desain sama tetapi kain fisik belum diketahui. Catat bukti dan ketidakpastian.
8. Gambar adalah salinan JPEG maksimal 1200 piksel, bukan file sumber penuh. Minta koordinator menunjukkan foto resolusi asli jika detail tidak cukup.
9. Tidak ada label AI, nama sumber, skor near-duplicate, atau kunci pemetaan dalam paket. Jangan distribusikan data foto di luar pakar yang berwenang. Aplikasi tidak mengirim data ke internet.
10. Aplikasi ini instrumen pengumpulan penilaian, bukan sistem autentikasi/validasi identitas pakar. Jangan berbagi profil browser. Status VERIFIED adalah deklarasi reviewer; koordinator tetap harus memverifikasi provenance dan adjudikasi.
"""
(out/'BACA_DULU.txt').write_text(guide,encoding='utf-8')
zip_path=A/'Endek_Expert_Review_PRIVATE.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
 for f in (html,out/'BACA_DULU.txt'):z.write(f,f.name)
with zipfile.ZipFile(zip_path) as z:assert z.namelist()==['Endek_Expert_Review.html','BACA_DULU.txt'] and z.testzip() is None
receipt={'status':'BUILT_PRIVATE_OFFLINE_PACKAGE','dataset_id':dataset_id,'morphology_images':len(m),'pairs':len(l),'image_entries':340,'source_hash_checks':340,'input_key_hashes':{'morphology':mid,'pairs':lid},'html_sha256':sha(html),'zip_sha256':sha(zip_path),'zip_bytes':zip_path.stat().st_size,'no_AI_label_fields_in_embedded_data':True,'no_test_images':True,'expert_verified_rows':0}
(A/'BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2))
