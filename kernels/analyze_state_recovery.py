"""E2 (docs/state_recovery_eval.md, P4): numerics of forward replay vs backward recovery on real
GDN states and records dumped by gdn_record_commit (GDN_RC_DUMP_DIR, R-067).

Per dump, layer, request: S0 [HV, V, K], records u [T, HV, V], k [T, HV, K], decay a [T, HV] and
n = num_sampled (the commit replays n steps). With S_{t+1} = a_t S_t + u_t k_t^T:
  truth   : fp64 forward from S0, S_0..S_T
  fwd32   : fp32 forward (what commit computes; production uses FMA, here mul+add)
  bwd32   : fp32 S_T (fp32 forward), then S_t = (S_{t+1} - u_t k_t^T) / a_t down to every t < T
Metrics per head: relative Frobenius error vs truth; amplification log10 prod_{j=t}^{T-1} 1/a_j.
Usage: python analyze_state_recovery.py <dump_dir> <out.json>
"""
import glob
import json
import sys

import torch

THRESH = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def q(x, ps=(0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)):
    x = x.flatten().double()
    x = x[torch.isfinite(x)] if x.numel() else x
    if x.numel() == 0:
        return {}
    return {str(p): float(torch.quantile(x, p)) if x.numel() < 16_000_000 else float(x.sort().values[int(p * (x.numel() - 1))])
            for p in ps}


def main(dump_dir, out_path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(f"{dump_dir}/dump_*.pt"))
    alphas, alphas_by_layer = [], {}
    min_alpha_head = []                                  # per (sample, head): min over the T records
    err_b = {m: [] for m in range(1, 10)}                # backward steps m = T - t -> rel err per head
    amp_b = {m: [] for m in range(1, 10)}
    err_f = {m: [] for m in range(1, 10)}                # forward steps m -> rel err per head
    actual = {"hybrid_dir": [], "hybrid_err": [], "hybrid_amp": [], "n": []}
    nonfinite = 0
    n_samples = 0
    for f in files:
        d = torch.load(f, map_location="cpu")
        for lname, L in d["layers"].items():
            S0 = L["S0"].to(dev, torch.float64)          # [m, HV, V, K]
            u = L["u"].to(dev, torch.float64)            # [m, T, HV, V]
            kk = L["k"].to(dev, torch.float64)           # [m, T, HV, K]
            a = L["decay"].to(dev, torch.float64)        # [m, T, HV]
            ns = L["num_sampled"].tolist()
            m_, T = a.shape[0], a.shape[1]
            alphas.append(a.flatten().float().cpu())
            alphas_by_layer.setdefault(lname, []).append(a.flatten().float().cpu())
            min_alpha_head.append(a.min(dim=1).values.flatten().float().cpu())
            # truth in fp64 and fp32 forward
            S64 = [S0]
            S32 = [S0.float()]
            for t in range(T):
                upd = u[:, t, :, :, None] * kk[:, t, :, None, :]
                S64.append(a[:, t, :, None, None] * S64[-1] + upd)
                S32.append(a[:, t, :, None, None].float() * S32[-1] + upd.float())
            # backward in fp32 from fp32 S_T
            Sb = S32[T].clone()
            back = {T: Sb}
            for t in range(T - 1, -1, -1):
                Sb = (Sb - (u[:, t, :, :, None] * kk[:, t, :, None, :]).float()) / a[:, t, :, None, None].float()
                back[t] = Sb
            loga = torch.log10(a.clamp_min(1e-300))  # [m, T, HV]
            for t in range(T):
                ref = S64[t]
                nrm = ref.flatten(2).norm(dim=-1).clamp_min(1e-30)             # [m, HV]
                eb = (back[t].double() - ref).flatten(2).norm(dim=-1) / nrm
                nonfinite += int((~torch.isfinite(eb)).sum())
                eb = torch.nan_to_num(eb, nan=float("inf"))
                amp = -loga[:, t:, :].sum(dim=1)                                # log10 prod 1/a_j
                err_b[T - t].append(eb.flatten().float().cpu())
                amp_b[T - t].append(amp.flatten().float().cpu())
            for t in range(1, T + 1):
                ref = S64[t]
                nrm = ref.flatten(2).norm(dim=-1).clamp_min(1e-30)
                ef = (S32[t].double() - ref).flatten(2).norm(dim=-1) / nrm
                err_f[t].append(ef.flatten().float().cpu())
            # the actual accepted length: D1 would go backward when T - n < n
            for i, n in enumerate(ns):
                n = int(n)
                actual["n"].append(n)
                if n >= T:
                    actual["hybrid_dir"].append("swap")
                    continue
                if T - n < n:
                    ref = S64[n][i]
                    e = ((back[n][i].double() - ref).flatten(1).norm(dim=-1) /
                         ref.flatten(1).norm(dim=-1).clamp_min(1e-30))
                    actual["hybrid_dir"].append("backward")
                    actual["hybrid_err"].append(torch.nan_to_num(e, nan=float("inf")).float().cpu())
                    actual["hybrid_amp"].append((-loga[i, n:, :].sum(dim=0)).float().cpu())
                else:
                    actual["hybrid_dir"].append("forward")
            n_samples += m_
    A = torch.cat(alphas)
    out = {"files": len(files), "layer_request_samples": n_samples, "nonfinite_backward_errors": nonfinite,
           "alpha": {"quantiles": q(A), "frac_below": {str(x): float((A < x).float().mean()) for x in (0.5, 0.1, 1e-2, 1e-3, 1e-4, 1e-6)}},
           "alpha_per_layer_p01": {k: float(torch.quantile(torch.cat(v).double(), 0.01)) for k, v in sorted(alphas_by_layer.items())},
           "min_alpha_per_head_over_T": q(torch.cat(min_alpha_head)),
           "backward_by_steps": {}, "forward_by_steps": {}}
    for m in range(1, 10):
        if not err_b[m]:
            continue
        e, amp = torch.cat(err_b[m]), torch.cat(amp_b[m])
        fin = torch.isfinite(e) & (e > 0)
        slope = None
        if fin.sum() > 10:
            x, y = amp[fin].double(), torch.log10(e[fin].double())
            slope = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum().clamp_min(1e-30))
        out["backward_by_steps"][m] = {"rel_err": q(e), "frac_above": {str(x): float((e > x).float().mean()) for x in THRESH},
                                       "log10_amplification": q(amp), "slope_log_err_vs_log_amp": slope}
        ef = torch.cat(err_f[m])
        out["forward_by_steps"][m] = {"rel_err": q(ef), "frac_above": {str(x): float((ef > x).float().mean()) for x in THRESH}}
    dirs = actual["hybrid_dir"]
    out["actual_n"] = {"count": len(dirs), "mean_n": sum(actual["n"]) / max(len(actual["n"]), 1),
                       "frac_swap": dirs.count("swap") / max(len(dirs), 1),
                       "frac_backward": dirs.count("backward") / max(len(dirs), 1),
                       "frac_forward": dirs.count("forward") / max(len(dirs), 1)}
    if actual["hybrid_err"]:
        he = torch.cat(actual["hybrid_err"])
        out["actual_n"]["backward_rel_err_per_head"] = q(he)
        out["actual_n"]["backward_frac_above"] = {str(x): float((he > x).float().mean()) for x in THRESH}
        out["actual_n"]["backward_log10_amplification"] = q(torch.cat(actual["hybrid_amp"]))
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1)[:20000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
