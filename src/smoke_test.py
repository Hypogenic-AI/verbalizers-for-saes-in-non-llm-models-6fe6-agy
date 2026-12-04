"""Cheap GPU smoke test to validate environment, models, and pretrained SAE checkpoints."""
import json
import os
import sys
import torch
import transformers
from transformers import AutoConfig, AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"Transformers: {transformers.__version__}")
print(f"HF_HOME: {os.environ.get('HF_HOME')}")

# 1. Inspect Chronos-T5-Small config & architecture
print("\n[1] Loading amazon/chronos-t5-small...")
chronos_cfg = AutoConfig.from_pretrained("amazon/chronos-t5-small")
print("Chronos config d_model:", chronos_cfg.d_model, "num_layers:", chronos_cfg.num_layers, "vocab_size:", chronos_cfg.vocab_size)
print("Chronos chronos_config:", getattr(chronos_cfg, "chronos_config", None))
chronos_model = AutoModelForSeq2SeqLM.from_pretrained("amazon/chronos-t5-small").to("cuda")
print("Chronos encoder blocks:", len(chronos_model.encoder.block))
del chronos_model

# 2. Inspect ESM-2-8M & InterPLM Layer 4 SAE checkpoint
print("\n[2] Loading facebook/esm2_t6_8M_UR50D and InterPLM Layer 4 SAE...")
esm_tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
esm_model = AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D").to("cuda")
print("ESM-2 hidden_size:", esm_model.config.hidden_size, "num_layers:", esm_model.config.num_hidden_layers)
sae_ckpt = torch.load("datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt", map_location="cpu", weights_only=False)
print("InterPLM checkpoint type:", type(sae_ckpt))
if isinstance(sae_ckpt, dict):
    for k, v in sae_ckpt.items():
        shape = tuple(v.shape) if hasattr(v, "shape") else type(v)
        print(f"  key={k}: {shape}")
del esm_model

# 3. Check Qwen verbalizer & judge model configs/tokenizers
print("\n[3] Checking Qwen/Qwen2.5-7B-Instruct and Qwen/Qwen3-14B availability...")
for mname in ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-14B"]:
    cfg = AutoConfig.from_pretrained(mname)
    tok = AutoTokenizer.from_pretrained(mname)
    print(f"  {mname}: hidden_size={cfg.hidden_size}, layers={cfg.num_hidden_layers}, vocab={cfg.vocab_size}")

# 4. Check sentence-transformers embedder
print("\n[4] Checking sentence-transformers/all-MiniLM-L6-v2...")
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
v = emb.encode(["upward linear trend", "periodic seasonal sine wave"])
print("  Embedding shape:", v.shape)

os.makedirs("results", exist_ok=True)
with open("results/smoke_test_ok.json", "w") as f:
    json.dump({
        "status": "ok",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "chronos_d_model": chronos_cfg.d_model,
        "chronos_num_layers": chronos_cfg.num_layers,
        "chronos_config": getattr(chronos_cfg, "chronos_config", None),
        "interplm_keys": list(sae_ckpt.keys()) if isinstance(sae_ckpt, dict) else str(type(sae_ckpt)),
    }, f, indent=2)
print("\nSMOKE TEST PASSED!")
