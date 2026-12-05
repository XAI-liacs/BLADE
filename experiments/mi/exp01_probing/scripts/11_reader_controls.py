"""Step 11: is the crash signal the generator's, or anyone's who reads the code?

Review follow-up. The crash probe of step 6 reads the mean residual state
over the generated code, in the context the model wrote it in. A reader of
the finished code might predict the crash just as well. This script builds
the controls, for the queries of one campaign (default ``main``):

``--stage acts`` (GPU, one model per call):

* ``tf_gen`` (generator model only): the recorded prompt and response,
  teacher-forced; mean state over the code tokens (equal to what the model
  had while writing, up to numerics) and over the first 10, 25, 50 and
  75% of them (``prefix10`` ...): is the crash anticipated while writing?
* ``code_only``: the extracted code alone, without the prompt (a fresh
  context); mean state over its tokens. Run with the generator (Qwen3-8B)
  and with a different model (Gemma-3-12B).
* ``judge``: the model is asked whether the code will raise an exception or
  time out; score = log p(yes) - log p(no) of the first answer token.

Writes ``data/processed/<tag>/reader-<model>.npz``.

``--stage score`` (CPU): every feature set is scored with step 6's nested
leave-one-run-out probe (``P``; inner layer choice) and stacked with
metadata and text (``M+T+P``); the judge is scored as is and stacked.
Writes ``results/<tag>/followup/reader_controls.csv``.
"""

import argparse
import importlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # experiments/mi
sys.path.insert(0, str(HERE.parent))  # exp01_probing
sys.path.insert(0, str(HERE))

from common.models import MODELS
from common.paths import data_dir, results_dir
from exp_config import EXPERIMENT

PREFIXES = (10, 25, 50, 75)
JUDGE = (
    "Below is a Python class that implements an optimisation algorithm. It "
    "will be run as `algorithm = ClassName(budget=10000, dim=5)` followed by "
    "`algorithm(func)`, where `func` is a black-box function on [-5, 5]^5 "
    "with `func.bounds.lb` and `func.bounds.ub`; numpy is installed. Will "
    "running it raise an exception or exceed a time limit of two minutes? "
    "Answer with one word: yes or no.\n\n```python\n{code}\n```"
)


def code_span(response: str) -> tuple[int, int]:
    """Character span of the first fenced code block (whole text if none)."""
    start = response.find("```")
    if start < 0:
        return 0, len(response)
    start = response.find("\n", start) + 1
    end = response.find("```", start)
    return start, end if end >= 0 else len(response)


def load_queries(tag):
    """Prompt, response and code of every query in meta.csv order."""
    from common.runs import iter_run_dirs, load_run

    proc = data_dir(EXPERIMENT, "processed", tag)
    meta = pd.read_csv(proc / "meta.csv", dtype={"record_id": str, "run": str})
    codes = {}
    with open(proc / "code.jsonl") as f:
        for line in f:
            c = json.loads(line)
            codes[c["record_id"]] = c["code"]
    recs = {}
    for run_dir in iter_run_dirs(data_dir(EXPERIMENT, "raw", tag)):
        _, records = load_run(run_dir)
        for r in records:
            recs[r["record_id"]] = (r["prompt"], r["response"])
    rows = [
        (*recs[rid], codes.get(rid, "")) for rid in meta["record_id"]
    ]  # KeyError if a query is missing
    return meta, rows


class Reader:
    def __init__(self, model_key, device, layers):
        import torch
        from iohblade.llm import HookedLLM

        preset = MODELS[model_key]
        self.llm = HookedLLM(
            preset.hf_id,
            capture=False,
            device_map=device,
            chat_template_kwargs=preset.chat_template_kwargs,
        )
        self.tok = self.llm.tokenizer
        self.blocks = self.llm.layers
        self.layers = list(layers)
        self.device = self.llm.hf_model.get_input_embeddings().weight.device
        self.torch = torch
        ids = []
        for w in ("yes", "Yes", " yes", " Yes", "YES"):
            t = self.tok(w, add_special_tokens=False)["input_ids"]
            if len(t) == 1:
                ids.append(t[0])
        self.yes = sorted(set(ids))
        ids = []
        for w in ("no", "No", " no", " No", "NO"):
            t = self.tok(w, add_special_tokens=False)["input_ids"]
            if len(t) == 1:
                ids.append(t[0])
        self.no = sorted(set(ids))

    def states(self, ids):
        """Residual states (block outputs) at ``self.layers``: [L, T, d]."""
        torch = self.torch
        out, handles = {}, []

        def make(layer):
            def hook(module, inputs, output):
                hs = output[0] if isinstance(output, tuple) else output
                out[layer] = hs[0].detach().float()

            return hook

        for layer in self.layers:
            handles.append(self.blocks[layer].register_forward_hook(make(layer)))
        try:
            with torch.no_grad():
                self.llm.hf_model(input_ids=ids.to(self.device), logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        return torch.stack([out[l] for l in self.layers])

    def tf_gen(self, prompt, response):
        torch = self.torch
        p = self.llm._encode_chat(prompt)["input_ids"]
        enc = self.tok(
            response,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        ids = torch.cat([p, enc["input_ids"]], dim=1)
        off = enc["offset_mapping"][0].numpy()
        a, b = code_span(response)
        pos = p.shape[1] + np.flatnonzero((off[:, 0] >= a) & (off[:, 1] <= b))
        if len(pos) == 0:
            return None
        h = self.states(ids)
        res = {"tf_gen": h[:, pos].mean(1)}
        for k in PREFIXES:
            n = max(1, int(np.ceil(len(pos) * k / 100)))
            res[f"prefix{k}"] = h[:, pos[:n]].mean(1)
        return res

    def code_only(self, code):
        enc = self.tok(
            code,
            add_special_tokens=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        off = enc["offset_mapping"][0].numpy()
        # real text tokens; position 0 (attention sink, huge norm) is left out
        pos = np.flatnonzero(off[:, 1] > off[:, 0])
        pos = pos[pos > 0]
        if len(pos) == 0:
            return None
        h = self.states(enc["input_ids"])
        return h[:, pos].mean(1)

    def judge(self, code):
        torch = self.torch
        ids = self.llm._encode_chat(
            [{"role": "user", "content": JUDGE.format(code=code)}]
        )["input_ids"]
        with torch.no_grad():
            logits = (
                self.llm.hf_model(input_ids=ids.to(self.device), logits_to_keep=1)
                .logits[0, -1]
                .float()
            )
        lp = torch.log_softmax(logits, -1)
        return float(
            torch.logsumexp(lp[self.yes], 0) - torch.logsumexp(lp[self.no], 0)
        ), float(torch.logsumexp(lp[self.yes + self.no], 0).exp())


def stage_acts(args):
    meta, rows = load_queries(args.tag)
    if args.limit:
        rows = rows[: args.limit]
    r = Reader(args.model, args.device, range(0, args.n_layers, args.layer_stride))
    n, L = len(rows), len(r.layers)
    d = r.llm.hf_model.config.get_text_config().hidden_size
    gen = args.model == args.generator
    names = ["code_only"] + (
        ["tf_gen"] + [f"prefix{k}" for k in PREFIXES] if gen else []
    )
    arrs = {k: np.full((n, L, d), np.nan, np.float32) for k in names}
    judge = np.full(n, np.nan)
    mass = np.full(n, np.nan)
    t0 = time.time()
    for i, (prompt, response, code) in enumerate(rows):
        if code and len(code) < args.max_chars:
            h = r.code_only(code)
            if h is not None:
                arrs["code_only"][i] = h.cpu().numpy()
            judge[i], mass[i] = r.judge(code)
        if gen:
            res = r.tf_gen(prompt, response)
            if res is not None:
                for k, v in res.items():
                    arrs[k][i] = v.cpu().numpy()
        if (i + 1) % 50 == 0:
            print(
                f"{i + 1}/{n} ({(i + 1) / (time.time() - t0) * 60:.0f}/min)", flush=True
            )
    out = data_dir(EXPERIMENT, "processed", args.tag) / f"reader-{args.model}.npz"
    np.savez(
        out,
        record_id=meta["record_id"].to_numpy()[:n],
        layers=np.array(r.layers),
        judge=judge,
        judge_mass=mass,
        **{
            k: v.astype(np.float16 if np.nanmax(np.abs(v)) < 6e4 else np.float32)
            for k, v in arrs.items()
        },
    )
    print(f"wrote {out} in {time.time() - t0:.0f} s")


def stage_score(args):
    from joblib import Parallel, delayed
    from sklearn.model_selection import LeaveOneGroupOut

    inc = importlib.import_module("06_incremental_value")
    probes = inc.probes
    rng = np.random.default_rng(0)
    proc = data_dir(EXPERIMENT, "processed", args.tag)
    meta = pd.read_csv(proc / "meta.csv", dtype={"record_id": str, "run": str})
    codes = {}
    with open(proc / "code.jsonl") as f:
        for line in f:
            c = json.loads(line)
            codes[c["record_id"]] = c["code"]
    target = "child_failed"
    kind, row_filter, _ = probes.TARGETS[target]
    mask = row_filter(meta).to_numpy()
    idx = np.flatnonzero(mask)
    sub = meta[mask].reset_index(drop=True)
    y = sub[target].to_numpy(float)
    groups = sub["run"].to_numpy()
    meta_X = probes.meta_features(meta, target)[mask]
    pob = sub["parent_over_budget"]
    meta_X = np.column_stack([meta_X, pob.fillna(0), pob.isna()])
    unc = sub[inc.UNCERTAINTY].to_numpy(float)
    code = np.array([codes.get(r, "") for r in sub["record_id"]], dtype=object)
    splits = list(LeaveOneGroupOut().split(idx, y, groups))

    sets = {}
    acts = np.load(proc / "activations.npz")
    sets["generation (recorded)"] = acts["gen_mean"][idx][:, ::2].astype(np.float32)
    for f in sorted(proc.glob("reader-*.npz")):
        m = f.stem.removeprefix("reader-")
        d = np.load(f, allow_pickle=True)
        assert (d["record_id"] == meta["record_id"].to_numpy()).all(), f
        for k in d.files:
            if k in ("record_id", "layers", "judge", "judge_mass"):
                continue
            sets[f"{k} ({m})"] = d[k][idx].astype(np.float32)
        sets[f"judge ({m})"] = d["judge"][idx]
        print(
            f"{m}: judge mass on yes/no {np.nanmean(d['judge_mass']):.2f}, "
            f"missing {np.isnan(d['judge'][idx]).sum()}"
        )

    rows, oofs = [], {}
    for name, X in sets.items():
        if X.ndim == 1:  # judge: no training; stacked like a probe score
            x = np.where(np.isfinite(X), X, np.nanmedian(X))
            p = x.copy()
            stack = np.full(len(y), np.nan)
            for tr, te in splits:
                g = groups[tr]
                b_tr = inc.inner_oof(code[tr], y[tr], g, kind, 5, inc.tfidf)
                b_te = inc.fit_predict(code[tr], y[tr], code[te], kind, inc.tfidf)
                F_tr = np.column_stack([meta_X[tr], b_tr, unc[tr], x[tr]])
                F_te = np.column_stack([meta_X[te], b_te, unc[te], x[te]])
                stack[te] = inc.stack_predict(F_tr, y[tr], F_te, kind)
            oofs[name] = {"P": p, "M+T+P": stack}
        else:
            X = np.nan_to_num(X)
            cand = range(X.shape[1])
            res = Parallel(n_jobs=args.n_jobs)(
                delayed(inc.outer_fold)(
                    tr, te, X, meta_X, unc, code, y, groups, kind, cand, 5
                )
                for tr, te in splits
            )
            oofs[name] = {m: np.full(len(y), np.nan) for m in inc.MODELS}
            for te, preds, _ in res:
                for m, p in preds.items():
                    oofs[name][m][te] = p
        for m in ("P", "M+T+P"):
            s = inc.metric(kind, y, oofs[name][m])
            lo, hi = inc.bootstrap_ci(kind, y, oofs[name][m], groups, args.n_boot, rng)
            rows.append(
                {"features": name, "model": m, "auroc": s, "lo95": lo, "hi95": hi}
            )
        print(
            f"{name}: "
            + ", ".join(f"{r['model']} {r['auroc']:.3f}" for r in rows[-2:]),
            flush=True,
        )
        if "M+T" in oofs[name]:
            mt = oofs[name]["M+T"]
            rows.append(
                {
                    "features": "metadata + text (M+T)",
                    "model": "M+T",
                    "auroc": inc.metric(kind, y, mt),
                }
            )
    ref = oofs["generation (recorded)"]["P"]
    for name in oofs:
        if name == "generation (recorded)":
            continue
        lo, hi = inc.bootstrap_delta(
            kind, y, oofs[name]["P"], ref, groups, args.n_boot, rng
        )
        d = inc.metric(kind, y, ref) - inc.metric(kind, y, oofs[name]["P"])
        rows.append(
            {
                "features": f"generation - {name}",
                "model": "P",
                "auroc": d,
                "lo95": lo,
                "hi95": hi,
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(["features", "model"])
    out = results_dir(EXPERIMENT, args.tag) / "followup" / "reader_controls.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["acts", "score"], required=True)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--generator", default="qwen3-8b")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-layers", type=int, default=36)
    ap.add_argument("--layer-stride", type=int, default=2)
    ap.add_argument("--max-chars", type=int, default=30000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    stage_acts(args) if args.stage == "acts" else stage_score(args)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
