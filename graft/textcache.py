"""Disk cache of the frozen LLM's lower-half activations for text prompts.

Both LLM halves are frozen, and the bridge sits at layer L, so the residual
stream entering layer L depends only on the text.  We compute it once.
"""
import os, hashlib
import torch


class TextCache:
    def __init__(self, llm, cache_dir: str):
        self.llm = llm
        tag = llm.name.replace("/", "__")
        os.makedirs(cache_dir, exist_ok=True)
        self.path_seq = os.path.join(cache_dir, f"{tag}__L{llm.layer}__seq.pt")
        self.path_last = os.path.join(cache_dir, f"{tag}__last_all.pt")
        self.seq_store = torch.load(self.path_seq) if os.path.exists(self.path_seq) else {}
        self.last_store = torch.load(self.path_last) if os.path.exists(self.path_last) else {}
        self._dirty = False
        # upper-layer keys/values of the prompt, and the base next-token logits
        self.path_kv = os.path.join(cache_dir, f"{tag}__L{llm.layer}__kv.pt")
        self.kv_store, self.base_store = torch.load(self.path_kv) if os.path.exists(self.path_kv) else ({}, {})
        self._kv_n = len(self.kv_store)

    @torch.no_grad()
    def _run(self, text):
        s = self.llm.format(text)
        ids = self.llm.tok(s, return_tensors="pt", add_special_tokens=False).input_ids
        out = self.llm.model(input_ids=ids, output_hidden_states=True, use_cache=True)
        hs = out.hidden_states
        L = self.llm.layer
        self.kv_store[text] = torch.stack([torch.stack([l.keys[0, :, :-1], l.values[0, :, :-1]])
                                           for l in out.cache.layers[L:]]).float().clone()   # (n_up,2,kvh,T-1,hd)
        self.base_store[text] = out.logits[0, -1].float().clone()
        self.seq_store[text] = hs[self.llm.layer][0].float().clone()
        self.last_store[text] = torch.stack([h[0, -1] for h in hs]).float().clone()  # (n_layers+1, d)
        self._dirty = True

    def seq(self, text):
        """(T,d) residual stream entering layer L for the chat-formatted prompt."""
        if text not in self.seq_store:
            self._run(text)
        return self.seq_store[text]

    def last(self, text, layer=None):
        """(d,) residual stream at the last position entering `layer`."""
        if text not in self.last_store:
            self._run_last([text])
        return self.last_store[text][self.llm.layer if layer is None else layer]

    @torch.no_grad()
    def _run_last(self, texts, batch: int = 16):
        """Last-position states only (all a selector or a question classifier needs): batched, nothing else kept."""
        tok = self.llm.tok; side = tok.padding_side; tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        try:
            for i in range(0, len(texts), batch):
                chunk = texts[i:i + batch]
                enc = tok([self.llm.format(t) for t in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
                hs = self.llm.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, output_hidden_states=True).hidden_states
                st = torch.stack([h[:, -1] for h in hs], 1).float()          # (B, n_layers+1, d)
                for t, v in zip(chunk, st):
                    self.last_store[t] = v.clone()
        finally:
            tok.padding_side = side
        self._dirty = True

    def warm_last(self, texts):
        """Compute the last-position states of many prompts in batches."""
        need = sorted({t for t in texts if t not in self.last_store}, key=len)
        if need:
            self._run_last(need)

    def warm(self, texts, kv=False):
        for t in texts:
            if t not in self.seq_store or t not in self.last_store or (kv and t not in self.kv_store):
                self._run(t)
        self.save()

    def base(self, text):
        """Base model's next-token logits for the prompt.  (V,)"""
        if text not in self.base_store:
            self._run(text)
        return self.base_store[text]

    def batch(self, texts):
        """Everything the fused forward pass needs for a batch of prompts."""
        for t in texts:
            if t not in self.kv_store:
                self._run(t)
        kvs = [self.kv_store[t] for t in texts]
        B, Tm = len(texts), max(k.shape[3] for k in kvs)
        k0 = kvs[0]
        K = torch.zeros(B, k0.shape[0], 2, k0.shape[2], Tm, k0.shape[4])
        mask = torch.zeros(B, Tm + 1, dtype=torch.long)
        pos = torch.zeros(B, 1, dtype=torch.long)
        for i, k in enumerate(kvs):
            T = k.shape[3]
            K[i, :, :, :, Tm - T:] = k
            mask[i, Tm - T:] = 1
            pos[i, 0] = T
        h_last = torch.stack([self.last_store[t][self.llm.layer] for t in texts])
        return dict(h_last=h_last, K=K, mask=mask, pos=pos, texts=list(texts))

    def save(self):
        if self._dirty:
            torch.save(self.seq_store, self.path_seq)
            torch.save(self.last_store, self.path_last)
            self._dirty = False
        if len(self.kv_store) != self._kv_n:
            torch.save((self.kv_store, self.base_store), self.path_kv)
            self._kv_n = len(self.kv_store)
