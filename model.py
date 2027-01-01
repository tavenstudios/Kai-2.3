import numpy as np, math, json
from tensor import Tensor, embedding_lookup, cross_entropy

class GPTConfig:
    def __init__(self, vocab_size=68, block_size=128, n_layer=5, n_head=4, n_embd=96):
        self.vocab_size=vocab_size; self.block_size=block_size; self.n_layer=n_layer; self.n_head=n_head; self.n_embd=n_embd
    def to_dict(self): return {"vocab_size":self.vocab_size,"block_size":self.block_size,"n_layer":self.n_layer,"n_head":self.n_head,"n_embd":self.n_embd}
    @classmethod
    def from_dict(cls,d): return cls(**{k:d[k] for k in ["vocab_size","block_size","n_layer","n_head","n_embd"]})

def _rand(rng, *shape, scale=0.02):
    return (rng.standard_normal(shape).astype(np.float32)*scale)

class GPT:
    def __init__(self, config, seed=0):
        self.config=config
        rng=np.random.default_rng(seed)
        C=config; D=C.n_embd
        self.params={}  # name -> Tensor
        def add(name, data):
            t=Tensor(data.astype(np.float32)); self.params[name]=t; return t
        add('tok_emb', _rand(rng, C.vocab_size, D))
        add('pos_emb', _rand(rng, C.block_size, D))
        for i in range(C.n_layer):
            add(f'l{i}.ln1_w', np.ones(D,dtype=np.float32)); add(f'l{i}.ln1_b', np.zeros(D,dtype=np.float32))
            add(f'l{i}.attn_w', _rand(rng, D, 3*D)); add(f'l{i}.attn_b', np.zeros(3*D,dtype=np.float32))
            add(f'l{i}.proj_w', _rand(rng, D, D)); add(f'l{i}.proj_b', np.zeros(D,dtype=np.float32))
            add(f'l{i}.ln2_w', np.ones(D,dtype=np.float32)); add(f'l{i}.ln2_b', np.zeros(D,dtype=np.float32))
            add(f'l{i}.fc_w', _rand(rng, D, 4*D)); add(f'l{i}.fc_b', np.zeros(4*D,dtype=np.float32))
            add(f'l{i}.mlp_w', _rand(rng, 4*D, D)); add(f'l{i}.mlp_b', np.zeros(D,dtype=np.float32))
        add('lnf_w', np.ones(D,dtype=np.float32)); add('lnf_b', np.zeros(D,dtype=np.float32))
        # causal mask constant (T,T)
        T=C.block_size
        mask=np.zeros((T,T),dtype=np.float32)
        mask[np.triu_indices(T,1)] = -1e9
        self.mask=mask
        self._mask_cache={}
    def param_list(self):
        return list(self.params.items())
    def count_params(self):
        return sum(p.data.size for p in self.params.values())
    def forward(self, idx):
        # idx: (B,T) int np array -> logits Tensor (B,T,V)
        C=self.config; D=C.n_embd; H=C.n_head; hd=D//H
        B,T = idx.shape
        x = embedding_lookup(self.params['tok_emb'], idx) + self.params['pos_emb'][:T]
        mask = self.mask[:T,:T]
        for i in range(C.n_layer):
            # attn block
            h = x.layer_norm(self.params[f'l{i}.ln1_w'], self.params[f'l{i}.ln1_b'])
            qkv = h @ self.params[f'l{i}.attn_w'] + self.params[f'l{i}.attn_b']  # (B,T,3D)
            qkv = qkv.reshape(B,T,3,H,hd).transpose(0,3,1,4,2)  # (B,H,T,hd,3) tricky
            # Actually reshape (B,T,3,H,hd) transpose to (B,H,T,hd,3) then slice last dim
            # Use getitem on last axis
            q = qkv[:,:,:,:,0]; k = qkv[:,:,:,:,1]; v = qkv[:,:,:,:,2]  # (B,H,T,hd)
            att = (q @ k.transpose(0,1,3,2)) * np.float32(1.0/math.sqrt(hd)) + mask
            att = att.softmax(axis=-1)
            y = att @ v  # (B,H,T,hd)
            y = y.transpose(0,2,1,3).reshape(B,T,D)
            y = y @ self.params[f'l{i}.proj_w'] + self.params[f'l{i}.proj_b']
            x = x + y
            # mlp
            h2 = x.layer_norm(self.params[f'l{i}.ln2_w'], self.params[f'l{i}.ln2_b'])
            m = (h2 @ self.params[f'l{i}.fc_w'] + self.params[f'l{i}.fc_b']).gelu()
            m = m @ self.params[f'l{i}.mlp_w'] + self.params[f'l{i}.mlp_b']
            x = x + m
        x = x.layer_norm(self.params['lnf_w'], self.params['lnf_b'])
        logits = x @ self.params['tok_emb'].transpose(1,0)
        return logits
    def loss(self, idx, targets):
        logits=self.forward(idx)
        return cross_entropy(logits, targets)
    # ---------- numpy inference ----------
    def _np_params(self):
        return {k:v.data for k,v in self.params.items()}
    def forward_np(self, idx):
        # idx (B,T) or (T,) -> logits np (...,V) no cache, full recompute
        P=self._np_params(); C=self.config; D=C.n_embd; H=C.n_head; hd=D//H
        single=False
        if idx.ndim==1: idx=idx[None,:]; single=True
        B,T=idx.shape
        x=P['tok_emb'][idx]+P['pos_emb'][:T]
        mask=self.mask[:T,:T]
        for i in range(C.n_layer):
            h=self._ln_np(x,P[f'l{i}.ln1_w'],P[f'l{i}.ln1_b'])
            qkv=h@P[f'l{i}.attn_w']+P[f'l{i}.attn_b']
            qkv=qkv.reshape(B,T,3,H,hd).transpose(0,3,1,4,2)
            q=qkv[:,:,:,:,0]; k=qkv[:,:,:,:,1]; v=qkv[:,:,:,:,2]
            att=(q@k.transpose(0,1,3,2))/math.sqrt(hd)+mask
            att=self._softmax_np(att)
            y=att@v
            y=y.transpose(0,2,1,3).reshape(B,T,D)
            y=y@P[f'l{i}.proj_w']+P[f'l{i}.proj_b']
            x=x+y
            h2=self._ln_np(x,P[f'l{i}.ln2_w'],P[f'l{i}.ln2_b'])
            m=self._gelu_np(h2@P[f'l{i}.fc_w']+P[f'l{i}.fc_b'])
            m=m@P[f'l{i}.mlp_w']+P[f'l{i}.mlp_b']
            x=x+m
        x=self._ln_np(x,P['lnf_w'],P['lnf_b'])
        logits=x@P['tok_emb'].T
        return logits[0] if single else logits
    @staticmethod
    def _ln_np(x,w,b,eps=1e-5):
        mean=np.mean(x,axis=-1,keepdims=True); var=np.var(x,axis=-1,keepdims=True)
        return (x-mean)/np.sqrt(var+eps)*w+b
    @staticmethod
    def _gelu_np(x):
        return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))
    @staticmethod
    def _softmax_np(x):
        x=x-np.max(x,axis=-1,keepdims=True); e=np.exp(x); return e/np.sum(e,axis=-1,keepdims=True)
    # KV cache generation
    def generate_fast(self, idx, max_new_tokens, tokenizer, temperature=0.45, top_k=8, repetition_penalty=1.0, stop_strings=("User:","Momo:"), rng=None, return_logits=False):
        # idx: list of ints (prompt)
        if rng is None: rng=np.random.default_rng(0)
        P=self._np_params(); C=self.config; D=C.n_embd; H=C.n_head; hd=D//H
        # caches: per layer K,V shape (H, T_sofar, hd)
        caches=[(np.zeros((H,0,hd),dtype=np.float32), np.zeros((H,0,hd),dtype=np.float32)) for _ in range(C.n_layer)]
        def step(token_id, pos):
            # token_id int, pos int -> logits (V,)
            x=P['tok_emb'][token_id]+P['pos_emb'][pos]  # (D,)
            for i in range(C.n_layer):
                h=self._ln_np(x,P[f'l{i}.ln1_w'],P[f'l{i}.ln1_b'])
                qkv=h@P[f'l{i}.attn_w']+P[f'l{i}.attn_b']  # (3D,)
                qkv=qkv.reshape(3,H,hd)
                q=qkv[0]; k=qkv[1]; v=qkv[2]  # (H,hd)
                K,V=caches[i]
                K=np.concatenate([K,k[:,None,:]],axis=1); V=np.concatenate([V,v[:,None,:]],axis=1)
                caches[i]=(K,V)
                # att: (H, T) 
                att=np.einsum('hd,htd->ht',q,K)/math.sqrt(hd)  # (H,T)
                att=self._softmax_np(att)
                y=np.einsum('ht,htd->hd',att,V)  # (H,hd)
                y=y.reshape(D)
                y=y@P[f'l{i}.proj_w']+P[f'l{i}.proj_b']
                x=x+y
                h2=self._ln_np(x,P[f'l{i}.ln2_w'],P[f'l{i}.ln2_b'])
                m=self._gelu_np(h2@P[f'l{i}.fc_w']+P[f'l{i}.fc_b'])
                m=m@P[f'l{i}.mlp_w']+P[f'l{i}.mlp_b']
                x=x+m
            x=self._ln_np(x,P['lnf_w'],P['lnf_b'])
            logits=x@P['tok_emb'].T
            return logits
        # prefill
        logits=None
        for pos,tok in enumerate(idx):
            if pos>=C.block_size: break
            logits=step(int(tok), pos)
        out=[]
        generated=[]
        all_logits=[]
        if logits is not None and return_logits:
            all_logits.append(logits.copy())
        for _ in range(max_new_tokens):
            if logits is None: break
            next_id=self._sample(logits, temperature, top_k, repetition_penalty, generated, rng)
            out.append(next_id); generated.append(next_id)
            # check stop
            text=tokenizer.decode(out)
            stopped=False
            for s in stop_strings:
                if s in text: stopped=True; break
            if stopped: break
            if len(idx)+len(out) >= C.block_size: break
            logits=step(int(next_id), len(idx)+len(out)-1)
            if return_logits:
                all_logits.append(logits.copy())
        return (out, all_logits) if return_logits else out
    @staticmethod
    def _sample(logits, temperature, top_k, repetition_penalty, generated, rng):
        logits=logits.astype(np.float64).copy()
        if repetition_penalty!=1.0 and generated:
            for tid in set(generated):
                if logits[tid]>0: logits[tid]/=repetition_penalty
                else: logits[tid]*=repetition_penalty
        if temperature<=0.01:
            return int(np.argmax(logits))
        logits=logits/temperature
        if top_k and top_k < len(logits):
            idx=np.argpartition(-logits, top_k)[:top_k]
            # keep only topk
            mask=np.full_like(logits, -1e9); mask[idx]=logits[idx]; logits=mask
        logits=logits-np.max(logits); e=np.exp(logits); p=e/np.sum(e)
        return int(rng.choice(len(p), p=p))
    def generate(self, idx, max_new_tokens, tokenizer, temperature=0.45, top_k=8, repetition_penalty=1.0, stop_strings=("User:","Momo:"), rng=None):
        # slow autograd-path generation (for verification) - uses forward_np equivalent? Use Tensor forward for first? Keep simple: use generate_fast logic but via forward_np each step
        if rng is None: rng=np.random.default_rng(0)
        ids=list(idx); out=[]
        for _ in range(max_new_tokens):
            window=ids[-self.config.block_size:]
            logits=self.forward_np(np.array(window,dtype=np.int64))[-1]
            nxt=self._sample(logits, temperature, top_k, repetition_penalty, out, rng)
            out.append(nxt); ids.append(nxt)
            text=tokenizer.decode(out)
            if any(s in text for s in stop_strings): break
        return out
    def save(self, path):
        data={k:v.data for k,v in self.params.items()}
        np.savez_compressed(path, **data)
    def load(self, path):
        z=np.load(path)
        for k in self.params:
            if k in z: self.params[k].data=z[k].astype(np.float32)
    def save_config(self, path, extra=None):
        d=self.config.to_dict()
        if extra: d.update(extra)
        with open(path,'w') as f: json.dump(d,f,indent=2)
