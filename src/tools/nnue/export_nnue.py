"""Quantize a trained pattern NNUE, write the engine weight file, and check the integer model.

Integer model (the engine computes exactly this, src/engine/nnue/nnue_eval.hpp):
  acc   = sum of 64 int16 rows + bias          (1.0 = 512)
  a     = clamp(acc, 0, 512)
  x     = min((a[k] * a[k + W/2]) >> 11, 127)  (1.0 = 128, uint8)
  zacc  = int8 l1 weights (1.0 = 64) . x + int32 bias      (1.0 = 8192)
  z     = clamp(zacc >> 6, 0, 127)              (1.0 = 128)
  oacc  = int16 out weights (1.0 = 1024) . z + int32 bias  (1 disc = 8192)
  lin   = sum of 64 int16 linear rows + int16 disc-count term (1 disc = 256)
  total = lin * 32 + oacc   (direct)            total = P_raw * 256 + oacc (residual, P_raw: 1 disc = 32)
  score = round half away from zero (total / 8192), clamped to [-64, 64]

File (little endian): "EGNNUE01", int32 [version, mode, rows, instances, W, H, buckets, ft_shift],
  int16 ft[rows][W] (version 1) or int8 ft[rows][W] (version 2), int16 ft_bias[W], int8 l1_w[buckets][H][W/2], int32 l1_b[buckets][H],
  int16 out_w[buckets][H], int32 out_b[buckets], int16 lin[buckets][rows], int16 num[buckets][65]
  (mode: 0 direct, 1 residual, 2 linear; absent parts are written as zeros)
Version 2 (--ft-int8, residual only): int8 rows in 1/64 (ft_shift = 3);
  acc = clamp(clamp(sum of 64 int8 rows, -4095, 4095) * 8 + bias, -32768, 32767), then as above.

Usage: python src/tools/nnue/export_nnue.py --run <run dir> [--model best.pt] --data <merged dir> --out <file.egnn>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import nnue_patterns as pat
from train_nnue import N_BUCKETS, Features, Net, SquareFeatures, load_split, make_net, to_tensors, bucket_of

MODES = {"direct": 0, "residual": 1, "linear": 2}


def quantize(model, mode, ft_int8=False):
    rows = model.ft.weight.shape[0] if mode != "linear" else model.lin.num_embeddings // N_BUCKETS  # 129 for the square input
    W, H = (model.width, model.hidden) if mode != "linear" else (0, 0)
    q = {}
    sd = {k: v.detach().cpu().double().numpy() for k, v in model.state_dict().items()}
    if mode != "linear":
        if ft_int8:
            q["ft"] = np.clip(np.round(sd["ft.weight"] * 64), -127, 127).astype(np.int8)
        else:
            q["ft"] = np.clip(np.round(sd["ft.weight"] * 512), -32768, 32767).astype(np.int16)
        q["ft_bias"] = np.clip(np.round(sd["ft_bias"] * 512), -32768, 32767).astype(np.int16)
        l1w = sd["l1.weight"].reshape(N_BUCKETS, H, W // 2)
        q["l1_w"] = np.clip(np.round(l1w * 64), -127, 127).astype(np.int8)
        q["l1_b"] = np.round(sd["l1.bias"].reshape(N_BUCKETS, H) * 8192).astype(np.int32)
        q["out_w"] = np.clip(np.round(sd["out.weight"] * 1024), -32768, 32767).astype(np.int16)  # (buckets, H)
        q["out_b"] = np.round(sd["out.bias"] * 131072).astype(np.int32)
    else:
        q["ft"] = np.zeros((rows, 0), np.int16)
        q["ft_bias"] = np.zeros(0, np.int16)
        q["l1_w"] = np.zeros((N_BUCKETS, 0, 0), np.int8)
        q["l1_b"] = np.zeros((N_BUCKETS, 0), np.int32)
        q["out_w"] = np.zeros((N_BUCKETS, 0), np.int16)
        q["out_b"] = np.zeros(N_BUCKETS, np.int32)
    if mode != "residual":
        q["lin"] = np.clip(np.round(sd["lin.weight"].reshape(N_BUCKETS, rows) * 256), -32768, 32767).astype(np.int16)
        q["num"] = np.clip(np.round(sd["num.weight"].reshape(N_BUCKETS, 65) * 256), -32768, 32767).astype(np.int16)
    else:
        q["lin"] = np.zeros((N_BUCKETS, rows), np.int16)
        q["num"] = np.zeros((N_BUCKETS, 65), np.int16)
    q["W"], q["H"] = W, H
    return q


def write_file(q, mode, path):
    with open(path, "wb") as f:
        f.write(b"EGNNUE01")
        int8_ft = q["ft"].dtype == np.int8
        f.write(np.array([2 if int8_ft else 1, MODES[mode], q["ft"].shape[0], len(pat.INSTANCES), q["W"], q["H"], N_BUCKETS, 3 if int8_ft else 0], np.int32).tobytes())
        for k in ("ft", "ft_bias", "l1_w", "l1_b", "out_w", "out_b", "lin", "num"):
            f.write(np.ascontiguousarray(q[k]).tobytes())


def q_forward(q, mode, idx, bucket, n_player, p_raw=None):
    """idx (N,64) int64, bucket (N,), n_player (N,); p_raw: production eval in 1/32 discs (residual)."""
    n = idx.shape[0]
    W = q["W"]
    total = np.zeros(n, np.int64)
    overflow = 0
    if mode != "linear":
        if q["ft"].dtype == np.int8:
            acc8 = q["ft"][idx].astype(np.int64).sum(1)
            overflow = int((np.abs(acc8) > 4095).any(1).sum())
            acc = np.clip(np.clip(acc8, -4095, 4095) * 8 + q["ft_bias"].astype(np.int64), -32768, 32767)
        else:
            acc = q["ft"][idx].astype(np.int64).sum(1) + q["ft_bias"].astype(np.int64)
            overflow = int((np.abs(acc) > 32767).any(1).sum())
        a = np.clip(acc, 0, 512)
        x = np.minimum((a[:, : W // 2] * a[:, W // 2:]) >> 11, 127)
        zacc = np.einsum("nk,nhk->nh", x, q["l1_w"][bucket].astype(np.int64)) + q["l1_b"][bucket]
        z = np.clip(zacc >> 6, 0, 127)
        oacc = (z * q["out_w"][bucket].astype(np.int64)).sum(1) + q["out_b"][bucket]
        total += oacc
    if mode == "residual":
        total += p_raw.astype(np.int64) * 256
    else:
        lin = q["lin"][bucket[:, None], idx].astype(np.int64).sum(1) + q["num"][bucket, n_player]
        total += lin * 32
    score = np.where(total >= 0, (total + 4096) // 8192, -((-total + 4096) // 8192))
    return np.clip(score, -64, 64), total, overflow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="best.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-check", type=int, default=400000)
    ap.add_argument("--n-vectors", type=int, default=2000)
    ap.add_argument("--ft-int8", action="store_true", help="int8 first layer (residual only)")
    ap.add_argument("--p-suffix", default=".p.f32", help="suffix of the P files (as train_nnue.py --p-suffix)")
    ap.add_argument("--patterns16", action="store_true", help="require a 16-pattern checkpoint")
    args = ap.parse_args()
    import train_nnue
    train_nnue.P_SUFFIX = args.p_suffix
    run = Path(args.run)
    targs = json.loads((run / "args.json").read_text(encoding="utf-8"))
    patterns16 = targs.get("patterns16", False)
    if args.patterns16 and not patterns16:
        ap.error("checkpoint uses 12 patterns")
    mode = targs["mode"]
    model = make_net(targs)
    model.load_state_dict(torch.load(run / args.model, map_location="cpu"))
    model.eval()
    if targs.get("fold"):
        # copy the canonical rows back to every row they stand for
        fold = torch.tensor(pat.fold_rows(patterns16), dtype=torch.long)
        with torch.no_grad():
            if mode != "linear":
                model.ft.weight.copy_(model.ft.weight[fold])
            if mode != "residual":
                lw = model.lin.weight.view(N_BUCKETS, len(fold))
                model.lin.weight.copy_(lw[:, fold].reshape(-1, 1))
    assert not args.ft_int8 or mode == "residual"
    q = quantize(model, mode, args.ft_int8)
    write_file(q, mode, args.out)

    # check: float model vs integer model on held-out transcripts
    va_a, va_p = load_split(args.data, "val_tr")
    rng = np.random.default_rng(1)
    sel = np.sort(rng.permutation(len(va_a))[: args.n_check])
    val = to_tensors(va_a, va_p, sel)
    # exported pattern rows are unfolded; the square input has its own rows
    feat = SquareFeatures(torch.device("cpu")) if targs.get("input") == "squares" else Features(torch.device("cpu"), patterns16=patterns16)
    P = val["P"]
    p_raw = np.round(P.numpy() * 32).astype(np.int64)
    outputs, scores, totals, vectors = [], [], [], []
    overflow = 0
    with torch.no_grad():
        for i in range(0, len(sel), 1024):
            sl = slice(i, i + 1024)
            st = feat.states(val["p"][sl], val["o"][sl])
            idx = feat.indices(st)
            bucket = bucket_of(val["e"][sl].long())
            n_player = (st == 1).sum(1)
            pred, _ = model(idx, bucket, n_player, P[sl])
            outputs.append(pred.numpy())
            score, total, over = q_forward(q, mode, idx.numpy(), bucket.numpy(), n_player.numpy(), p_raw[sl])
            scores.append(score)
            totals.append(total)
            overflow += over
            if i < args.n_vectors:
                vectors.extend(idx[:args.n_vectors-i].tolist())
    out_f, score_q, total_q = map(np.concatenate, (outputs, scores, totals))
    y = val["s"].numpy().astype(np.float64)
    e = val["e"].numpy()
    rep = {"mode": mode, "overflow_positions": overflow, "n": int(len(sel))}
    for name, v in (("float", out_f), ("int_raw", total_q / 8192.0), ("int_rounded", score_q), ("P_rounded", np.clip(np.where(P.numpy() >= 0, np.floor(P.numpy() + 0.5), -np.floor(-P.numpy() + 0.5)), -64, 64))):
        err = (v - y) ** 2
        rep[name] = {"all": float(err.mean()), "30-59": float(err[e >= 30].mean())}
    rep["float_vs_int_mean_abs"] = float(np.abs(out_f - total_q / 8192.0).mean())
    print(json.dumps(rep, indent=1))
    Path(args.out).with_suffix(".check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

    # test vectors for the engine: boards, expected indices, expected integer total
    nv = min(args.n_vectors, len(sel))
    with open(Path(args.out).with_suffix(".vectors.txt"), "w", encoding="utf-8", newline="\n") as f:
        for i in range(nv):
            pv = int(val["p"][i]) & ((1 << 64) - 1)
            ov = int(val["o"][i]) & ((1 << 64) - 1)
            f.write(f"{pv:016x} {ov:016x} {int(p_raw[i])} {int(total_q[i])} {int(score_q[i])} " + " ".join(str(int(v)) for v in vectors[i]) + "\n")


if __name__ == "__main__":
    main()
