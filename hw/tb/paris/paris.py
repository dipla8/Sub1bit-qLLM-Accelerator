"""Runs a prompt through the RTL of the complete accelerator with the real quantized weights (started by run.sh).

  1. converts the checkpoint into the accelerator's DDR contents (once per checkpoint)
  2. runs the bit-exact software model (golden/): it gives the expected hidden state after every layer and how many
     tokens the next word has, so that the simulation stops exactly at the end of that word
  3. compiles the simulator (once, and after RTL changes)
  4. simulates the RTL: every layer is compared with the software model; before a token is chosen the state of the
     device is drawn to a PNG
Nothing about the answer is built in: the simulated hardware only gets the prompt ids."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

import model_data as M

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RTL = HERE.parents[1] / "rtl"
WORK = Path(os.environ.get("PARIS_WORK", Path.home() / "hwbuild" / "paris"))
CORE = ("bf16_pkg addtree_pipe sync_fifo sign_addtree in_quant out_conv x_feed lowrank_slice slice_reduce rmsnorm "
        "rope fwht ew_bf16 attn_head kv_cache bram_sdp buf_reader decoder_layer uram_sdp weight_streamer embed_fetch "
        "token_loop token_ctrl row_dot stream_topk exact_max v4_lmhead lm_head rope_fetch rd_share lm_pstream "
        "lm_rfetch accel_core").split()
MHZ, EOS, MAX_TOKENS, MAX_SENTENCE = 300, 151643, 8, 64
THREADS = min(4, os.cpu_count() or 1)
VFLAGS = ["-O3", "--x-assign", "fast", "--x-initial", "fast", "--threads", str(THREADS)]
TTY = sys.stdout.isatty()


def say(s=""):
    print(("\r\033[K" if TTY else "") + s, flush=True)


def live(s):
    """A status line that the next output replaces (only on a terminal)."""
    if TTY:
        print("\r\033[K  " + s, end="", flush=True)


def dur(s):
    s = int(s)
    return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


def die(msg):
    say(f"\nERROR: {msg}")
    sys.exit(1)


class Step:
    def __init__(self, text):
        self.text, self.t = text, time.time()
        live(text + " ...")

    def bar(self, i, n):
        live(f"{self.text} ... {i}/{n}")

    def done(self, note=""):
        say(f"  {self.text:<34} {note or dur(time.time() - self.t)}")


# ---------------------------------------------------------------- tokens and words
class Text:
    def __init__(self, nv):
        self.nv, self.tok = nv, None
        f = WORK / "tokenizer.json"
        try:
            if not f.exists():
                urllib.request.urlretrieve("https://huggingface.co/Qwen/Qwen3-1.7B-Base/resolve/main/tokenizer.json", f"{f}.part")
                os.replace(f"{f}.part", f)
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(f))
        except OSError as e:
            die(f"no tokenizer: put Qwen3's tokenizer.json at {f} ({e})")

    def ids(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def text(self, ids):
        return self.tok.decode([int(i) for i in np.atleast_1d(ids)], skip_special_tokens=False)

    def word_goes_on(self, ids, nxt):
        """Is token nxt still part of the word that ids (the generated tokens so far) end with?"""
        if nxt == EOS:
            return False
        a, b = self.text(ids), self.text(list(ids) + [nxt])
        if a.endswith("\ufffd"):                           # half of a multi-byte character
            return True
        new = b[len(a):]
        if not new or (a.strip() and not a.rstrip()[-1:].isalnum()):
            return False                                   # the output is punctuation, not a word
        return new[0].isalnum() or new.startswith("\ufffd") or (new[0] in "'’-" and new[1:2].isalpha())

    def ends_sentence(self, i):
        s = self.text(i)
        return "\n" in s or s.rstrip().endswith((".", "!", "?"))


# ---------------------------------------------------------------- preparation
def prepare_model(ck, path):
    st = Path(path).stat()
    src = hashlib.sha256((HERE / "model_data.py").read_bytes()).hexdigest()
    key = hashlib.sha256(f"{Path(path).resolve()} {st.st_size} {st.st_mtime_ns} {src} {M.NCH}".encode()).hexdigest()[:12]
    out = WORK / f"model_{key}"
    s = Step("Weights -> DDR contents")
    if (out / "ok").exists():
        s.done("ready (from the last run)")
        return out
    need = ck.nl * M.WPL * 64 * M.NCH + ck.nv * 7200
    if shutil.disk_usage(WORK).free < 1.2 * need:
        die(f"{need / 1e9:.1f} GB of free disk space needed in {WORK}")
    out.mkdir(parents=True, exist_ok=True)
    s.bar(0, ck.nl)
    M.write_model(ck, out, s.bar)
    (out / "ok").touch()
    s.done()
    return out


def software_run(ck, data, ids, txt, sentence=False, extra=0):
    """Greedy until the word (or the sentence and `extra` more words) is complete. Returns the generated ids and the model object (its hidden
    states)."""
    s = Step("Software model (reference)")
    sw = M.SoftwareModel(ck, data)

    def prog(i, nl):
        s.bar(i, nl)
    out = [sw.step(ids, prog)]
    while sentence and out[-1] != EOS and len(out) < MAX_SENTENCE and not txt.ends_sentence(out[-1]):
        out.append(sw.step([out[-1]], prog))
    base = len(out)
    while extra and out[-1] != EOS and len(out) < MAX_SENTENCE:
        nxt = sw.step([out[-1]], prog)
        words = [w for w in txt.text(out[base:]).split() if any(c.isalnum() for c in w)] if out[base:] else []
        if len(words) >= extra and not txt.word_goes_on(out, nxt):
            sw.h.pop()                                     # as below: only needed to see where the word ends
            break
        out.append(nxt)
    while not sentence and out[-1] != EOS and len(out) < MAX_TOKENS:
        nxt = sw.step([out[-1]], prog)
        if not txt.word_goes_on(out, nxt):
            sw.h.pop()                                     # that pass was only needed to see where the word ends
            break
        out.append(nxt)
    sw.h = sw.h[:len(ids) + len(out) - 1]
    np.stack([np.stack(x) for x in sw.h]).astype("<u2").tofile(data / "gold.bin")
    s.done()
    return out, sw


def build(nl, nv):
    files = [RTL / f"{n}.sv" for n in CORE] + [HERE / "ddr_file.sv", HERE / "paris_tb.sv", HERE / "sim.cpp"]
    ver = subprocess.run(["verilator", "--version"], capture_output=True, text=True, check=False).stdout
    key = hashlib.sha256(b"".join(f.read_bytes() for f in files) + f"{nl} {nv} {M.NCH} {VFLAGS} {ver}".encode()).hexdigest()
    out = WORK / f"sim_{nl}_{nv}_{M.NCH}"
    s = Step("Simulator (Verilator)")
    exe = out / "Vparis_tb"
    if exe.exists() and (out / "key").exists() and (out / "key").read_text() == key:
        s.done("ready (from the last run)")
        return exe
    live("Simulator (Verilator) ... compiling, takes some minutes")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "cfg.h").write_text(f"enum : long {{ NL = {nl}, NV = {nv}, PMAX = {M.PMAX}, WPL = {M.WPL}, NCH = {M.NCH}, KVBASE = 1 << 20, AUXBASE = 1 << 21 }};\n")
    with open(out / "build.log", "w") as log:
        r = subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", str(min(4, os.cpu_count() or 1)), "--top-module",
                            "paris_tb", f"-GNL={nl}", f"-GNV={nv}", f"-GPMAX={M.PMAX}",
                            f"-GNCH={M.NCH}", f"-GWPL={M.WPL}", f"-GOCN={M.OCN}", f"-GBWN={755 if M.NCH == 4 else 1000}", *VFLAGS, "-Wno-fatal", "-Wno-WIDTH",
                            "--Mdir", str(out), "-CFLAGS", f"-O2 -march=native -I{out}", *map(str, files)],
                           stdout=log, stderr=subprocess.STDOUT, check=False)
    if r.returncode or not exe.exists():
        die(f"the simulator did not compile, see {out / 'build.log'}")
    (out / "key").write_text(key)
    s.done()
    return exe


# ---------------------------------------------------------------- the simulation
def read_pick(f):
    p = {"ddr": [], "cand": []}
    for ln in Path(f).read_text().splitlines():
        k, *v = ln.split()
        v = [int(x) for x in v]
        if k in ("ddr", "cand"):
            p[k].append(v)
        else:
            p[k] = v[0]
    # exact logit of a candidate: pm * 2^e * 2^ez (rtl/lm_head.sv)
    p["cand"] = sorted(({"ch": c, "id": i, "logit": pm * 2.0 ** (e + p["ez"])} for c, i, pm, e in p["cand"]),
                       key=lambda x: (-x["logit"], x["id"]))
    return p


def simulate(exe, data, ids, want, sw, txt, nl, results, args):
    plen, names = len(ids), [repr(txt.text(i)) for i in ids]
    cmd = [str(exe), str(data), str(plen), str(len(want)), str(EOS), str(int(args.keep_going)), *map(str, ids)]
    if shutil.which("systemd-inhibit"):                    # keep the laptop awake while it runs
        t = ["systemd-inhibit", "--what=sleep:idle", "--who=paris", "--why=RTL simulation", "--mode=block"]
        if subprocess.run([*t, "true"], capture_output=True, check=False).returncode == 0:
            cmd = t + cmd
    total = (plen + len(want) - 1) * nl * (29500 if M.NCH == 4 else 14500) + len(want) * (10000 + args.nv * 24 // M.NCH) + 130000   # cycles, estimated
    w = max(len(n) for n in names + ["token"]) + 2
    say(f"\n  {'token':<{w}} {'layers':>7} {'cycles':>11} {'at ' + str(MHZ) + ' MHz':>12}   compared with the software model")
    say("  " + "-" * (w + 68))
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
    got, tokens, lay_at, start, t0, first = [], [], [], 0, time.time(), None
    where, code, pick = "loading the on-chip weights", None, None

    def status(cyc):
        el = time.time() - t0
        left = el / cyc * max(total - cyc, 0) if cyc > 20000 else 0
        live(f"{where}   {min(99, 100 * cyc // total)}%   running {dur(el)}" + (f", about {dur(left)} left" if left else ""))
    try:
        for ln in p.stdout:
            k, *v = ln.split()
            if k == "L":
                pos, lay, cyc, bad = map(int, v)
                lay_at.append(cyc)
                where = f"{names[pos]}  layer {lay + 1}/{nl}"
                status(cyc)
                if bad:
                    first = first or (pos, lay, bad)
                    if not args.keep_going:
                        continue
                if lay == nl - 1:
                    c = cyc - start
                    tokens.append({"name": names[pos], "layers": c, "lm": 0})
                    say(f"  {names[pos]:<{w}} {nl:>3}/{nl:<3} {c:>11,} {c / MHZ / 1000:>9.2f} ms   "
                        + ("identical after every layer" if not first else f"DIFFERENT since token {first[0]}, layer {first[1]}"))
                    start = cyc
                    where = f"{names[pos]} done, next token" if pos < plen - 1 else f"scoring all {args.nv:,} words of the vocabulary"
                    if pos >= plen - 1:
                        status(cyc)
            elif k == "C":
                status(int(v[0]))
            elif k == "K":                                 # chosen but not out yet: draw the device
                pick = read_pick(data / "pick.txt")
                n = len(got) + 1
                tokens[-1]["lm"] = pick["cycle"] - start
                live("drawing the state of the device")
                info = {"prompt": txt.text(ids + got), "names": names, "tokens": tokens, "pick": pick, "n": n, "of": len(want),
                        "pos": plen + len(got) - 1, "nl": nl, "nv": args.nv, "pmax": M.PMAX, "mhz": MHZ,
                        "identical": first is None, "elapsed": time.time() - t0}
                top = pick["cand"][:10]
                lens = sw.lens(info["pos"], [c["id"] for c in top])
                png = results / f"before_token_{n}.png"
                try:                                       # a problem with the picture must not lose the run
                    import snapshot
                    snapshot.draw(info, lens, txt, png)
                except Exception as e:
                    say(f"  (the picture could not be drawn: {e!r})")
                say(f"\n  All layers done. Before the hardware gives its choice (new token {n} of {len(want)}):" if len(want) > 1 else
                    "\n  All layers done. The best scores just before the hardware gives its choice:")
                say(f"\n    {'':3} {'word':<18} {'score':>8} {'probability':>12}")
                for r, (c, pr) in enumerate(zip(top[:5], lens["p"])):
                    say(f"    {r + 1:>2}. {txt.text(c['id'])!r:<18} {c['logit']:>8.2f} {100 * pr:>11.1f}%")
                if png.exists():
                    say(f"\n    picture of the device: {png}")
                if png.exists() and not args.no_open and os.environ.get("DISPLAY") and shutil.which("xdg-open"):
                    subprocess.Popen(["xdg-open", str(png)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                p.stdin.write("\n")
                p.stdin.flush()
            elif k == "G":
                i, cyc, last = map(int, v)
                got.append(i)
                names.append(repr(txt.text(i)))
                start = cyc
                ok = i == want[len(got) - 1]
                say(f"\n  >>> generated: {txt.text(i)!r}   (id {i}, lm_head {tokens[-1]['lm']:,} cycles, "
                    + ("same as the software model)" if ok else f"but the software model chose {txt.text(want[len(got) - 1])!r})"))
                if not last:
                    say("      not finished, the next token follows\n")
            elif k == "E":
                code, cyc = int(v[0]), int(v[1])
        p.wait()
    except KeyboardInterrupt:
        say("\n  Stopped.")
        sys.exit(130)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    if first:
        say(f"\n  FAILED: the hardware first differs from the software model at token {first[0]} ({names[first[0]]}), "
            f"layer {first[1]} (counted from 0), in {first[2]} of 64 words.")
    if code is None or code == 3:
        die("the simulation stopped working" if code is None else "no progress for 2,000,000 cycles: the hardware hangs")
    ok = code == 0 and got == want
    word = txt.text(got) if got else ""
    if got:
        say(f"\n  {txt.text(ids)}\033[1m{word}\033[0m" if TTY else f"\n  {txt.text(ids)}{word}")
        say(f"\n  {cyc:,} cycles = {cyc / MHZ / 1000:.1f} ms on the board at {MHZ} MHz; simulated in {dur(time.time() - t0)}")
    say(f"  RESULT: {'PASS, hardware and software agree in every layer and every token' if ok else 'FAIL'}")
    (results / "result.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "slices_and_lm_units": M.NCH, "prompt": txt.text(ids), "prompt_ids": ids, "generated_ids": got, "generated": word,
        "software_ids": want, "pass": ok, "cycles": cyc, "tokens": tokens, "top": (pick or {}).get("cand", [])[:10],
        "first_difference": first}, indent=1))
    return ok


def main():
    ap = argparse.ArgumentParser(prog="run.sh", description="Run a prompt on the simulated accelerator, one new word.")
    ap.add_argument("checkpoint", help="the quantized model, for example qwen3-1.7b-nq-1bit.pt")
    ap.add_argument("prompt", nargs="?", default="The capital of France is")
    ap.add_argument("--software-only", action="store_true", help="only the software model: the answer in about a minute")
    ap.add_argument("--sentence", action="store_true", help=f"generate to the end of the sentence (at most {MAX_SENTENCE} tokens)")
    ap.add_argument("--extra-words", type=int, default=0, metavar="N", help="go on for N words after the sentence (implies --sentence)")
    ap.add_argument("--no-open", action="store_true", help="do not open the picture")
    ap.add_argument("--keep-going", action="store_true", help="do not stop at the first wrong layer")
    ap.add_argument("--ids", help=argparse.SUPPRESS)       # token ids instead of the prompt (small test models)
    args = ap.parse_args()
    args.sentence |= args.extra_words > 0
    if not Path(args.checkpoint).is_file():
        die(f"no such file: {args.checkpoint}")
    try:
        ck = M.Checkpoint(args.checkpoint)
        args.nv, txt = ck.nv, Text(ck.nv)
        ids = [int(x) for x in args.ids.split(",")] if args.ids else txt.ids(args.prompt)
        if not ids or len(ids) + (MAX_SENTENCE if args.sentence else MAX_TOKENS) >= M.PMAX or max(ids) >= ck.nv:
            die("the prompt is empty, too long, or not in the model's vocabulary")
        say(f"\n  Prompt  {txt.text(ids)!r}  ({len(ids)} tokens)")
        say(f"  Model   {Path(args.checkpoint).name}: {ck.nl} layers, {ck.nv:,} words in the vocabulary\n")
        data = prepare_model(ck, args.checkpoint)
        want, sw = software_run(ck, data, ids, txt, args.sentence, args.extra_words)
        if args.software_only:
            say(f"\n  {txt.text(ids)}{txt.text(want)}      (software model only, {len(want)} token{'s' * (len(want) > 1)})")
            return
        exe = build(ck.nl, ck.nv)
    except M.BadModel as e:
        die(str(e))
    results = ROOT / "paris_results" / time.strftime("%Y-%m-%d_%H-%M-%S")
    results.mkdir(parents=True)
    say(f"  The {'text' if args.sentence else 'next word'} has {len(want)} new token{'s' * (len(want) > 1)}; the text is not shown until the hardware gives it.")
    sys.exit(0 if simulate(exe, data, ids, want, sw, txt, ck.nl, results, args) else 1)


if __name__ == "__main__":
    main()
