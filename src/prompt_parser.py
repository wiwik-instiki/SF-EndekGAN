"""Limited Indonesian text parser for model input; no learned NL understanding claim."""
import re,json
from pathlib import Path
def parse(text):
    t=' '.join(text.lower().split()).strip(' .')
    # Exact clauses only; unknown descriptions never silently dropped.
    m=re.fullmatch(r'(?:motif (?:kain )?endek(?: bali)? )?(.+?) (merah|biru|hijau|kuning|ungu|krem|jingga|emas|putih|hitam) dengan latar(?: belakang)? (merah|biru|hijau|kuning|ungu|krem|jingga|emas|putih|hitam),?\s+(?:pola |susunan )?(berulang simetris|diagonal|berselang-seling|kisi diagonal|baris horizontal|baris vertikal)',t)
    if not m:raise ValueError('Format belum didukung: motif [objek] [warna] dengan latar [warna], pola [susunan].')
    motif,fg,bg,layout=m.groups()
    if fg==bg:raise ValueError('Warna motif dan latar harus berbeda')
    if not re.fullmatch(r'(?:bunga teratai|bunga|burung merak|burung|kupu-kupu|belah ketupat|roset|ornamen silang)',motif):raise ValueError('Motif di luar kosakata pilot')
    return dict(structure_prompt=f'motif: {motif}; layout: {layout}',palette_prompt=f'warna: {fg}; latar: {bg}',scope='restricted text parser; not general language understanding')
def encode_for_checkpoint(text,vocab):
    import torch
    spec=parse(text);all_unknown=[];tensors=[]
    for k in ['structure_prompt','palette_prompt']:
        words=re.findall(r'\w+|[-]',spec[k]);unknown=[w for w in words if w not in vocab]
        all_unknown.extend(unknown)
        ids=[vocab.get(w,1) for w in words]
        tensors.append(torch.tensor([ids[:64]+[0]*max(0,64-len(ids))]))
    if all_unknown:raise ValueError('Token tidak tersedia pada checkpoint: '+', '.join(sorted(set(all_unknown))))
    return tensors,spec
if __name__=='__main__':
    a=parse('Motif Endek bunga teratai merah dengan latar hitam, pola berulang simetris.')
    b=parse('Motif Endek bunga teratai biru dengan latar hitam, pola berulang simetris.')
    c=parse('Motif Endek belah ketupat biru dengan latar hitam, pola diagonal.')
    assert a['structure_prompt']==b['structure_prompt'] and a['palette_prompt']!=b['palette_prompt'] and b['structure_prompt']!=c['structure_prompt']
    for p in ['Motif Endek naga merah dengan latar hitam, pola diagonal','Motif Endek bunga merah dengan latar hitam, pola acak','Motif Endek bunga merah dengan latar hitam, pola diagonal dan efek metalik']:
        try:parse(p)
        except ValueError:continue
        raise AssertionError('unsupported prompt accepted')
    r={'status':'PASS','supported_examples':3,'unsupported_rejected':3,'actual_checkpoint_inference':False}
    Path(__file__).with_name('PROMPT_PARSER_SMOKE.json').write_text(json.dumps(r,indent=2));print(r)
