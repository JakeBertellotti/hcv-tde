"""Train the MLP and transformer once on synthetic data and record what PyTorch does:
layer-by-layer tensor shapes, per-epoch loss / grad norm / LR / validation AP, and the
transformer's [CLS] attention over a light curve.

    python scripts/trace_torch.py [--out outputs/torch_trace.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from synthetic import make_sample  # noqa: E402

from tdeclf.cv import group_kfold  # noqa: E402
from tdeclf.dataset import build_dataset  # noqa: E402
from tdeclf.features import build_feature_table  # noqa: E402
from tdeclf.models.mlp import MLPSpec, TabularPreprocessor  # noqa: E402
from tdeclf.models.transformer import TransformerSpec, collate, subsample  # noqa: E402

MLP_PARAMS = dict(hidden=64, n_layers=2, dropout=0.2, lr=3e-3, weight_decay=1e-4, epochs=60, batch_size=64)
TF_PARAMS = dict(d_model=64, n_heads=4, n_layers=2, dropout=0.1, lr=1e-3, weight_decay=1e-2, keep_frac=0.8)


def record_shapes(model, run_forward) -> list[dict]:
    """Forward hooks on leaf modules, with each TransformerEncoderLayer reported as one
    block; returns [{module, type, out_shape, params}] in execution order."""
    rows, hooks = [], []
    blocks = [n for n, m in model.named_modules() if isinstance(m, torch.nn.TransformerEncoderLayer)]
    for name, mod in model.named_modules():
        inside_block = any(name.startswith(b + ".") for b in blocks)
        is_leaf = not list(mod.children())
        if name == "" or inside_block or not (is_leaf or name in blocks):
            continue

        def hook(m, inp, out, name=name):
            o = out[0] if isinstance(out, tuple) else out
            rows.append({"module": name, "type": type(m).__name__, "out_shape": list(o.shape),
                         "params": sum(p.numel() for p in m.parameters())})
        hooks.append(mod.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        run_forward()
    for h in hooks:
        h.remove()
    return rows


def print_shapes(title, input_desc, rows):
    print(f"\n{title} forward pass ({input_desc})")
    for r in rows:
        print(f"  {r['module']:<28} {r['type']:<26} -> {str(tuple(r['out_shape'])):<16} {r['params']:>7,} params")


def cls_attention(model, x, mask) -> list[np.ndarray]:
    """Re-run the encoder layer by layer with need_weights=True; returns per-layer
    [CLS]->token attention (averaged over heads), padding removed."""
    model.eval()
    with torch.no_grad():
        tok = model.value_proj(x[..., 1:4]) + model.band_emb(x[..., 4].long()) + model.time_enc(x[..., 0])
        h = torch.cat([model.cls.expand(len(x), -1, -1), tok], dim=1)
        m = torch.cat([torch.zeros_like(mask[:, :1]), mask], dim=1)
        out = []
        for layer in model.encoder.layers:  # norm_first=True layout
            z = layer.norm1(h)
            a, w = layer.self_attn(z, z, z, key_padding_mask=m, need_weights=True, average_attn_weights=True)
            h = h + a
            h = h + layer._ff_block(layer.norm2(h))
            out.append(w[0, 0, 1:][~mask[0]].numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/torch_trace.json")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--easy", action="store_true", help="separable synthetic classes")
    args = ap.parse_args()
    torch.set_num_threads(4)

    print(f"Building {args.n} synthetic objects and fitting features...")
    labels, lcs = make_sample(n=args.n, tde_frac=0.15, seed=7, hard=not args.easy)
    data = build_dataset(build_feature_table(labels, lcs), lcs, max_peak_mag=None)
    tr, va = next(group_kfold(4, 0).split(data.X, data.y, data.groups))
    y_va = data.y[va]
    print(f"train {len(tr)} ({data.y[tr].sum()} TDE)  val {len(va)} ({y_va.sum()} TDE)  "
          f"pos_weight={(len(tr) - data.y[tr].sum()) / data.y[tr].sum():.2f}")
    trace_out = {"split": {"train": len(tr), "val": len(va), "train_tde": int(data.y[tr].sum()),
                           "val_tde": int(y_va.sum())}}

    # ---------------- MLP ----------------
    X = data.X.to_numpy(float)
    prep = TabularPreprocessor().fit(X[tr])  # identical to what fit_predict builds internally
    Xva = torch.from_numpy(prep.transform(X[va]))
    hist = []

    def mlp_trace(epoch, model, stats):
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(Xva)).numpy()
        model.train()
        stats["val_ap"] = float(average_precision_score(y_va, p))
        hist.append({"epoch": epoch, **stats})
        if epoch % 10 == 0 or epoch == MLP_PARAMS["epochs"] - 1:
            print(f"  [mlp] epoch {epoch:3d}  loss {stats['loss']:.4f}  |grad| {stats['grad_norm']:.3f}  "
                  f"lr {stats['lr']:.2e}  val AP {stats['val_ap']:.3f}")

    print("\nMLP training")
    captured = {}
    spec = MLPSpec()
    orig = spec.fit_predict

    def mlp_trace_with_model(epoch, model, stats):
        captured["model"] = model
        mlp_trace(epoch, model, stats)
    p_mlp = orig(data, tr, va, MLP_PARAMS, seed=0, trace=mlp_trace_with_model)
    mlp_model = captured["model"]
    shapes = record_shapes(mlp_model, lambda: mlp_model(Xva[:8]))
    print_shapes("MLP", f"input {tuple(Xva[:8].shape)}", shapes)
    trace_out["mlp"] = {"params": MLP_PARAMS, "history": hist, "shapes": shapes,
                        "input": {"shape": [8, Xva.shape[1]], "note": "9 features + 9 missingness flags"},
                        "n_params": sum(p.numel() for p in mlp_model.parameters()),
                        "final_val_ap": float(average_precision_score(y_va, p_mlp))}

    # ------------- Transformer -------------
    tspec = TransformerSpec(max_len=200, epochs=30, batch_size=32)
    xv, mv = collate([subsample(data.seqs[j], 200, None) for j in va])
    hist = []

    def tf_trace(epoch, model, stats):
        captured["tf"] = model
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(xv, mv)).numpy()
        model.train()
        stats["val_ap"] = float(average_precision_score(y_va, p))
        hist.append({"epoch": epoch, **stats})
        if epoch % 5 == 0 or epoch == tspec.epochs - 1:
            print(f"  [transformer] epoch {epoch:3d}  loss {stats['loss']:.4f}  |grad| {stats['grad_norm']:.3f}  "
                  f"lr {stats['lr']:.2e}  val AP {stats['val_ap']:.3f}")

    print("\nTransformer training")
    p_tf = tspec.fit_predict(data, tr, va, TF_PARAMS, seed=0, trace=tf_trace)
    tf = captured["tf"]
    shapes = record_shapes(tf, lambda: tf(xv[:8], mv[:8]))
    print_shapes("Transformer", f"input {tuple(xv[:8].shape)}, padding mask {tuple(mv[:8].shape)}", shapes)

    # Attention for the highest-scoring TDE and highest-scoring non-TDE in validation.
    examples = []
    for want, label in ((1, "TDE"), (0, "non-TDE")):
        cand = va[y_va == want]
        j = cand[np.argmax(p_tf[y_va == want])]
        x1, m1 = collate([subsample(data.seqs[j], 200, None)])
        att = cls_attention(tf, x1, m1)
        seq = x1[0][~m1[0]].numpy()
        examples.append({"oid": data.table.loc[j, "oid"], "label": label,
                         "score": float(p_tf[list(va).index(j)]),
                         "t_days": (seq[:, 0] * 100).round(1).tolist(),
                         "mag": (seq[:, 3] * 2 + 18).round(3).tolist(),
                         "band": ["r" if b else "g" for b in seq[:, 4]],
                         "attention": [a.round(5).tolist() for a in att]})

    trace_out["transformer"] = {"params": TF_PARAMS, "history": hist, "shapes": shapes,
                                "input": {"shape": list(xv[:8].shape), "mask_shape": list(mv[:8].shape),
                                          "channels": ["t/100d", "flux/peak", "err/peak", "(mag-18)/2", "band"]},
                                "n_params": sum(p.numel() for p in tf.parameters()),
                                "final_val_ap": float(average_precision_score(y_va, p_tf)),
                                "attention_examples": examples}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(trace_out))
    print(f"\nMLP val AP {trace_out['mlp']['final_val_ap']:.3f}   "
          f"Transformer val AP {trace_out['transformer']['final_val_ap']:.3f}   "
          f"(base rate {y_va.mean():.3f})  -> {args.out}")


if __name__ == "__main__":
    main()
