"""Precompute frozen ESM-2 per-residue embeddings for every unique protein (ver2.0)."""
import os, hashlib, torch


@torch.no_grad()
def build_esm_table(seqs, device, cache_dir=os.environ.get("ESM_CACHE", "/content/cache" if os.path.isdir("/content") else "./cache"), model_name="facebook/esm2_t12_35M_UR50D",
                    max_len=1022, bs=16):
    """Return (pid_map {seq: idx}, table [N, Lmax, D] float16 on CPU). Row 0..N-1 follow `seqs` order."""
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5(("|".join(seqs) + model_name).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"esm_{key}.pt")
    if os.path.exists(path):
        table = torch.load(path)
        return {s: i for i, s in enumerate(seqs)}, table
    from transformers import AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).half().to(device).eval()
    lens = [min(len(s), max_len) for s in seqs]
    table = torch.zeros(len(seqs), max(lens), model.config.hidden_size, dtype=torch.float16)
    order = sorted(range(len(seqs)), key=lambda i: lens[i])
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([seqs[i][:max_len] for i in idx], return_tensors="pt", padding=True).to(device)
        h = model(**enc).last_hidden_state                      # [B, T, D]; token 0 = <cls>
        for j, i in enumerate(idx):
            table[i, :lens[i]] = h[j, 1:1 + lens[i]].cpu()
    torch.save(table, path)
    del model
    return {s: i for i, s in enumerate(seqs)}, table
