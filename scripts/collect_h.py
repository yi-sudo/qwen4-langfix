import os
from config import CAPTURE_FILE, MODEL_DIR, SGLANG_URL, WORK_DIR
import json, torch, requests, os, time
import sys
from transformers import AutoTokenizer
# python collect_h.py [DS.json] [OUT.pt]   (v3c: lang_ds3.json -> hcap_ds3.pt; v4: lang_ds_v4new.json -> hcap_v4new.pt)
DS=sys.argv[1] if len(sys.argv)>1 else "lang_ds3.json"
OUT=sys.argv[2] if len(sys.argv)>2 else "hcap_ds3.pt"
M=MODEL_DIR
tok=AutoTokenizer.from_pretrained(M,trust_remote_code=True)
ds=json.load(open(DS))
def ids_for(msgs,gen):
    r=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=gen,enable_thinking=False)
    return list(r["input_ids"] if isinstance(r,dict) else r)
H=[];Y=[];L=[];N=[]
langs=sorted(set(l for l,_,_ in ds)); print(langs)
t0=time.time(); bad=0
for n,(lang,q,text) in enumerate(ds):
    pre=ids_for([{"role":"user","content":q}],True)
    full=ids_for([{"role":"user","content":q},{"role":"assistant","content":text}],False)
    if full[:len(pre)]!=pre:
        bad+=1; continue
    ctoks=tok.encode(text,add_special_tokens=False)
    # 內容 token 在 full 裡的位置
    st=len(pre)
    while st<len(full) and full[st:st+len(ctoks[:3])]!=ctoks[:3]: st+=1
    if st>=len(full): bad+=1; continue
    en=st+len(ctoks)
    if os.path.exists(CAPTURE_FILE): os.remove(CAPTURE_FILE)
    r=requests.post(SGLANG_URL+"/generate",json={"input_ids":full[:en],"sampling_params":{"max_new_tokens":1,"temperature":0},"return_logprob":True,"logprob_start_len":0}).json()
    h=torch.load(CAPTURE_FILE)
    if h.shape[0]!=en: bad+=1; continue
    js=list(range(st-1,en-1))            # 位置 j 預測 token j+1（內容 token）
    H.append(h[js]); Y.append(torch.tensor(full[st:en])); L+= [langs.index(lang)]*len(js)
    if n%200==0: print(n, round(time.time()-t0), "bad",bad, flush=True)
H=torch.cat(H); Y=torch.cat(Y); L=torch.tensor(L)
torch.save({"H":H,"Y":Y,"L":L,"langs":langs},os.path.join(WORK_DIR,OUT))
print("done",H.shape,"bad",bad, {l:int((L==i).sum()) for i,l in enumerate(langs)})
