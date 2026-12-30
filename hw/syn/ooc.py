#!/usr/bin/env python3
"""Bottom-up out-of-context synthesis of accel_u250, for machines too small to synthesize it in one go.

Every heavy block is synthesized once, at the parameters it has in accel_u250, in its own Vivado process. Its parents
see it as a black box, so no run ever holds the whole design. The totals are sum(count x block), logic of the parents
included. Timing is post-synthesis (estimated wires) and covers the paths inside one block only: paths that cross a
block boundary, and everything placement decides (SLR crossings), are not checked here.

    python3 hw/syn/ooc.py                  run everything that is not up to date, then print the table
    python3 hw/syn/ooc.py sign_addtree ...   run these blocks (again)
    python3 hw/syn/ooc.py --report         only print the table
    python3 hw/syn/ooc.py --rereport [..]  repeat the reports from the saved checkpoints, no synthesis
    OOC_NCH=8 python3 hw/syn/ooc.py ...    the same for 8 slices + 8 lm_head units (the blocks of accel_core only: there
                                           is no board wrapper for it yet, so the shell side is not in the sum)
    python3 hw/syn/ooc.py --link [..]      put the synthesized blocks back together and time the paths between them

Columns in / out / thru: the slowest path from an input port to a register, from a register to an output port, and
straight through, in ns (setup and clock uncertainty included). WNS doesn't contain them. For two connected blocks,
out + in (+ thru of what lies between) must stay well below the 3.333 ns period. That sum lacks the parent's own logic
between the two: Vivado has no timing start or end point at a black box. --link closes this gap: each group in LINKS is
a block with its children's checkpoints in place of the black boxes, so every path between them is timed as a whole.
Identical siblings are linked once where the group would not fit in memory (the others stay black boxes).

Logs, reports and checkpoints go to ~/hwbuild/syn/<block>/. Vivado is $VIVADO, or the one in PATH, or
~/20*/Vivado/bin/vivado. One Vivado at a time, with a memory cap (systemd-run) that leaves the desktop alone.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HW = Path(__file__).resolve().parents[1]
RTL = HW / "rtl"
OUT = Path.home() / "hwbuild" / "syn"
PART = "xcu250-figd2104-2L-e"
PERIOD = 3.333
KEEP_FREE_MB = 700      # RAM left to the rest of the system
# Keeps synth_design in one process. Otherwise Vivado starts a second copy of itself for larger blocks, with its own
# 2 GB copy of the device, even with maxThreads 1 (sign_accum: over 5.3 GB instead of 3.5 GB). Undocumented parameters,
# found in Vivado 2025.1; another version may reject them.
ONE_PROCESS = ("rt::set_parameter asyncLoadPart false; rt::set_parameter parallelMinSize 2000000000; "
               "rt::set_parameter parallelTimingMinSize 2000000000; rt::set_parameter minJobsForParallel 1000")

# name: (top, count in accel_u250, parameters, own sources, black boxes)
FIFO, TREE, PKG = "sync_fifo", "addtree_pipe", "bf16_pkg"
N = int(os.environ.get("OOC_NCH", "4"))      # memory channels = slices = lm_head units
RS = 1504 // N          # ranks per slice
NVC = 151936 // N       # lm_head rows per channel
WPL, OCN = {4: (24224, 7), 8: (12176, 0)}[N]
BLOCKS = {
    "sign_addtree": ("sign_addtree", N, dict(LANES=512, GL=32, XW=16, DZ=0, SHW=1, ZW=30, YW=40), [FIFO, TREE], []),
    "in_quant_6144": ("in_quant", 1, dict(IN=6144, PL=32, XW=16, GROUP=0, DZ=0, SHW=1, EW=12), [FIFO], []),
    "x_feed": ("x_feed", 1, dict(NS=N, IN=6144, LANES=512, PL=32, XW=16, GROUP=0, DZ=0, SHW=1, EW=12, XWW=4,
                                 CW=4 + (RS - 1).bit_length()), [FIFO], ["in_quant"]),
    "lowrank_slice": ("lowrank_slice", N, dict(IN=6144, OUT=6144, RS=RS, LANES=512, XW=16, DZ=0, SHW=1, YW=40, PL=32,
                                               EW=12),
                      [FIFO], ["sign_addtree"]),
    "slice_reduce": ("slice_reduce", 1, dict(NS=N, IL=16, YW=40, OW=42, EW=12), [FIFO, TREE], []),
    "out_conv": ("out_conv", 1, dict(LANES=32, YW=42, OL=32, EW=12), [FIFO], []),
    "rmsnorm_2048": ("rmsnorm", 1, dict(N=2048, PL=32), [PKG, FIFO], []),
    "rmsnorm_128": ("rmsnorm", 1, dict(N=128, PL=32), [PKG, FIFO], []),
    "ew_add": ("ew_bf16", 1, dict(OP=0, PL=32), [PKG, FIFO], []),
    "ew_silu": ("ew_bf16", 1, dict(OP=1, PL=32), [PKG, FIFO], []),
    "rope": ("rope", 1, dict(HD=128, PL=32), [PKG, FIFO], []),
    "fwht": ("fwht", 1, dict(HD=128, PL=32, TGW=8), [PKG, FIFO], ["in_quant"]),
    "attn_head": ("attn_head", 4, dict(G=2, HD=128, KW=8, VW=8, PL=32), [FIFO],
                  ["in_quant", TREE, "attn_vlane", "attn_olane"]),
    "attn_tree": (TREE, 8, dict(N=64, W=24), [], []),
    "attn_vlane": ("attn_vlane", 512, dict(NWV=2, VBW=1, VW=8, WVW=24, ACCW=48, SAW=7), [], []),
    "attn_olane": ("attn_olane", 128, dict(ACCW=48, OEW=27), [], []),
    "kv_cache": ("kv_cache", 4, dict(AW=26, HPC=2, NL=28, PMAX=2048, BASE=1 << 20, LW=5, PW=16), [], []),
    "decoder_layer": ("decoder_layer", 1, dict(NL=28, LW=5, PW=16, PMAX=2048, AW=26, KVBASE=1 << 20, NS=N),
                      [PKG, FIFO, "bram_sdp", "buf_reader"],
                      ["x_feed", "lowrank_slice", "slice_reduce", "out_conv", "rmsnorm", "ew_bf16", "rope", "fwht", "attn_head",
                       "kv_cache"]),
    "in_quant_2048": ("in_quant", 1, dict(IN=2048, PL=32, XW=16, GROUP=0, DZ=0, SHW=1, EW=12), [FIFO], []),
    "in_quant_128": ("in_quant", 5, dict(IN=128, PL=32, XW=16, GROUP=0, DZ=0, SHW=1, EW=12), [FIFO], []),   # fwht, attn_head
    "row_dot_int4": ("row_dot", N, dict(H=2048, WW=4, XW=16, PL=32, ACCW=32, SBW=27), [FIFO, TREE], []),
    "row_dot_int8": ("row_dot", N, dict(H=2048, WW=8, XW=16, PL=32, ACCW=36, SBW=35), [FIFO, TREE], []),
    "stream_topk": ("stream_topk", N, dict(K=64, SW=40, IW=18), [], []),
    "v4_lmhead": ("v4_lmhead", N, dict(H=2048, NV=NVC, V0=0, STEP=N, K=64, PL=32, IW=18), ["exact_max"],
                  ["row_dot", "stream_topk"]),
    "lm_head": ("lm_head", 1, dict(H=2048, NV=151936, NCH=N, K=64, PL=32, IW=18), ["exact_max"],
                ["in_quant", "v4_lmhead"]),
    "weight_streamer": ("weight_streamer", N, dict(AW=26, BASE=0, NWORDS=28 * WPL, BURST=64, FD=256, OCN=OCN),
                        [FIFO, "uram_sdp"], []),
    "axi_bridge_4": ("axi_bridge", 1, dict(NR=4, WAW=58, RFD=128, MAXW=16), [FIFO], []),
    "axi_bridge_3": ("axi_bridge", 3, dict(NR=3, WAW=58, RFD=128, MAXW=16), [FIFO], []),
    "accel_u250": ("accel_u250", 1, {},
                   [PKG, FIFO, "embed_fetch", "token_loop", "token_ctrl", "rope_fetch", "rd_share", "lm_pstream",
                    "lm_rfetch", "accel_core", "ctrl_regs", "accel_axi"],
                   ["decoder_layer", "weight_streamer", "lm_head", "axi_bridge"]),
}
if N != 4:              # no wrapper with N memory channels yet
    for _b in ("axi_bridge_4", "axi_bridge_3", "accel_u250"):
        del BLOCKS[_b]
# Where each parent holds its children: block -> instances, relative to the parent
K4, KN = range(4), range(N)
KIDS = {
    "x_feed": {"in_quant_6144": ["u_a"]},
    "lowrank_slice": {"sign_addtree": ["u_b"]},
    "attn_head": {"in_quant_128": ["u_a"], "attn_tree": [f"kdot[{g}].u_tree" for g in range(2)],
                  "attn_vlane": [f"pg[{g}].pl[{i}].u_v" for g in range(2) for i in range(64)],
                  "attn_olane": [f"olane[{i}].u_o" for i in range(32)]},
    "fwht": {"in_quant_128": ["u_a"]},
    "decoder_layer": {"x_feed": ["u_xf"], "lowrank_slice": [f"slice[{c}].u_slice" for c in KN], "slice_reduce": ["u_reduce"],
                      "out_conv": ["u_oc"], "rmsnorm_2048": ["u_rn"], "rmsnorm_128": ["u_qn"], "ew_add": ["u_skip"],
                      "ew_silu": ["u_silu"], "rope": ["u_rope"], "fwht": ["u_fwht"],
                      "attn_head": [f"chan[{c}].u_attn" for c in K4], "kv_cache": [f"chan[{c}].u_kv" for c in K4]},
    "v4_lmhead": {"row_dot_int4": ["u_p"], "row_dot_int8": ["u_r"], "stream_topk": ["u_k"]},
    "lm_head": {"in_quant_2048": ["u_a"], "v4_lmhead": [f"ch[{c}].u_v4" for c in KN]},
    "accel_u250": {"weight_streamer": [f"u_kernel/u_core/ch[{c}].u_ws" for c in K4],
                   "decoder_layer": ["u_kernel/u_core/u_layer"], "lm_head": ["u_kernel/u_core/u_lm"],
                   "axi_bridge_4": ["u_kernel/br[0].u_br"],
                   "axi_bridge_3": [f"u_kernel/br[{c}].u_br" for c in K4[1:]]},
}
# group: (parent, instances left as black boxes, as a regular expression on their full path). Together the timed groups
# hold every connection between two blocks at least once; of identical siblings the first stands for all where all
# would not fit in 8 GB. "full" is the whole chip: it fits as a netlist but not with a timing analysis on top, so it is
# only checked for completeness and counted.
LINKS = {
    "slice": ("lowrank_slice", None),
    "attn": ("attn_head", None),
    "fwht": ("fwht", None),
    "lm": ("lm_head", None),
    "layer": ("decoder_layer", r"(slice|chan)\[[1-7]\].*"),
    "top": ("accel_u250", r".*u_layer/((slice|chan)\[[1-7]\]\.\w+|u_(oc|skip|silu|qn|fwht|reduce))|.*u_core/ch\[[1-7]\]\.u_ws"
                          r"|.*u_lm/ch\[[1-7]\]\.u_v4"),
    "full": ("accel_u250", None),
}
NO_TIMING = {"full"}
ROWS = {"LUT": "CLB LUTs", "LUTRAM": "LUT as Memory", "FF": "CLB Registers", "BRAM": "Block RAM Tile", "URAM": "URAM",
        "DSP": "DSPs"}


def where(block):
    """The block's result directory: the ones whose parameters or ports depend on N have their own for N != 4."""
    own = N != 4 and block in ("x_feed", "lowrank_slice", "slice_reduce", "decoder_layer", "v4_lmhead", "lm_head", "weight_streamer")
    return OUT / (f"{block}_n{N}" if own else block)


SAME_FILE = {"attn_vlane": "attn_head", "attn_olane": "attn_head"}      # modules that share their parent's file


def src(name):
    name = SAME_FILE.get(name, name)
    return HW / "board" / "u250" / "accel_u250.sv" if name == "accel_u250" else RTL / f"{name}.sv"


def sources(block):
    top, _, _, own, boxes = BLOCKS[block]
    return [src(s) for s in own + [top]], [src(b) for b in boxes]


def stub(name):
    """The module's header (parameters and ports) as a black box."""
    m = re.search(rf"^module {name}\b.*?^\);", src(name).read_text(encoding="utf-8"), re.S | re.M)
    if not m:
        sys.exit(f"{src(name)}: no header of module {name} found")
    return f"(* black_box *)\n{m.group(0)}\nendmodule\n"


def vivado():
    if os.environ.get("VIVADO"):
        return os.environ["VIVADO"]
    found = shutil.which("vivado") or next(iter(sorted(Path.home().glob("20*/Vivado/bin/vivado"), reverse=True)), None)
    return str(found) if found else sys.exit("Vivado not found: set $VIVADO")


def script(block, d):
    synth = synth_script(block, d)
    clk = "ap_clk" if BLOCKS[block][0] == "accel_u250" else "clk"
    return synth, report_script(block, clk)


def synth_script(block, d):
    top, _, params, _, _ = BLOCKS[block]
    own, boxes = sources(block)
    names = BLOCKS[block][4]
    files = [str(f) for f in own]
    for k, f in enumerate(own):
        inside = [b for b in names if SAME_FILE.get(b) and src(b) == f]
        if inside:                      # leave the black boxes' bodies out of a copy of the parent's file
            text = f.read_text(encoding="utf-8")
            for b in inside:
                text = re.sub(rf"^module {b}\b.*?^endmodule\n", "", text, flags=re.S | re.M)
            (d / f.name).write_text(text, encoding="utf-8")
            files[k] = str(d / f.name)
    if boxes:
        text = "\n".join(stub(b) for b in names)
        if "import bf16_pkg" in text and RTL / "bf16_pkg.sv" not in own:
            files.insert(0, str(RTL / "bf16_pkg.sv"))
        (d / "stubs.sv").write_text(text, encoding="utf-8")
        files.append(str(d / "stubs.sv"))
    clk = "ap_clk" if top == "accel_u250" else "clk"
    (d / "clk.xdc").write_text(f"create_clock -name clk -period {PERIOD} [get_ports {clk}]\n")
    gen = " ".join(f"{k}={v}" for k, v in params.items())
    # The reports run in a second process, after synthesis has given its memory back.
    return f"""set_param general.maxThreads 1
set_param synth.maxThreads 1
set_param synth.elaboration.rodinMoreOptions {{{ONE_PROCESS}}}
create_project -in_memory -part {PART}
read_verilog -sv {{{" ".join(files)}}}
read_xdc clk.xdc
synth_design -top {top} -part {PART} -mode out_of_context{f" -generic {{{gen}}}" if gen else ""}
write_checkpoint -force {block}.dcp
puts OOC_SYNTH_OK
"""


def report_script(block, clk):
    return f"""set_param general.maxThreads 1
open_checkpoint {block}.dcp
report_utilization -file util.rpt
report_utilization -hierarchical -file util_hier.rpt
report_ram_utilization -file ram.rpt
report_timing -max_paths 5 -file timing.rpt
set p [get_timing_paths -max_paths 1]
puts "OOC_WNS [expr {{[llength $p] ? [get_property SLACK $p] : "none"}}]"
puts "OOC_PATH [expr {{[llength $p] ? "[get_property STARTPOINT_PIN $p] -> [get_property ENDPOINT_PIN $p]" : ""}}]"
# Block boundary, not part of the WNS above: time from the clock edge that launches at a port (or arrives at one)
set ins [filter [all_inputs] {{NAME != {clk}}}]
set_input_delay -clock clk 0 $ins
set_output_delay -clock clk 0 [all_outputs]
foreach {{k from to}} [list IN $ins [all_registers] OUT [all_registers] [all_outputs] THRU $ins [all_outputs]] {{
  set p [get_timing_paths -quiet -max_paths 1 -from $from -to $to]
  if {{[llength $p]}} {{
    puts "OOC_$k [expr {{{PERIOD} - [get_property SLACK $p]}}] [get_property STARTPOINT_PIN $p] -> [get_property ENDPOINT_PIN $p]"
  }}
}}
"""


def meminfo(key):
    return int(re.search(rf"^{key}:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M).group(1)) // 1024


def batch(d, name, tcl):
    """Runs one Vivado under the memory cap; returns its log and an error text (empty if fine)."""
    (d / f"{name}.tcl").write_text(tcl, encoding="utf-8")
    log = d / f"{name}.log"
    log.unlink(missing_ok=True)
    cmd = [vivado(), "-mode", "batch", "-nojournal", "-log", log.name, "-source", f"{name}.tcl"]
    if shutil.which("systemd-run"):
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={meminfo('MemAvailable') - KEEP_FREE_MB}M",
               "-p", "MemorySwapMax=0", "nice"] + cmd
    rc = subprocess.run(cmd, cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    if rc:
        time.sleep(5)       # a killed Vivado's helpers take a moment to give their memory back
    text = log.read_text(errors="replace") if log.exists() else ""
    err = re.search(r"^ERROR.*", text, re.M)
    if rc or err:
        return text, err.group(0)[:300] if err else f"exit {rc}, no error in {log}: probably out of memory"
    return text, ""


def run(block):
    d = where(block)
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").unlink(missing_ok=True)
    print(f"{block:15s} running, {meminfo('MemAvailable')} MB available ...", end=" ", flush=True)
    t0 = time.time()
    synth, rep = script(block, d)
    _, err = batch(d, "synth", synth)
    log, err = ("", err) if err else batch(d, "report", rep)
    mins = (time.time() - t0) / 60
    if err:
        print(f"FAILED after {mins:.1f} min: {err}")
        return False
    save(d, log, mins)
    print(f"done in {mins:.1f} min")
    return True


def rereport(block):
    """Repeats the reports from the saved checkpoint, without synthesizing."""
    d = where(block)
    old = json.loads((d / "result.json").read_text())
    top = BLOCKS[block][0]
    log, err = batch(d, "report", report_script(block, "ap_clk" if top == "accel_u250" else "clk"))
    if err:
        print(f"{block}: {err}")
        return False
    stamp = (d / "result.json").stat()
    save(d, log, old["minutes"])
    os.utime(d / "result.json", ns=(stamp.st_atime_ns, stamp.st_mtime_ns))       # as old as its synthesis
    return True


def save(d, log, mins):
    wns = re.search(r"^OOC_WNS (\S+)", log, re.M)
    util = (d / "util.rpt").read_text()
    res = {"wns": None if wns.group(1) == "none" else float(wns.group(1)), "minutes": round(mins, 1),
           "path": re.search(r"^OOC_PATH (.*)", log, re.M).group(1)}
    for k in ("IN", "OUT", "THRU"):
        m = re.search(rf"^OOC_{k} (\S+) (.*)", log, re.M)
        res[k], res[k + "_path"] = (round(float(m.group(1)), 3), m.group(2)) if m else (None, "")
    for k, row in ROWS.items():
        m = re.search(rf"^\|\s*{row}\*?\s*\|\s*([\d.]+)\s*\|.*?\|\s*([\d.]+)\s*\|\s*<?[\d.]+\s*\|\s*$", util, re.M)
        res[k], res[k + "_avail"] = (float(m.group(1)), float(m.group(2))) if m else (0.0, None)
    (d / "result.json").write_text(json.dumps(res, indent=1))


def cells(parent, leave, at="", out=None):
    """{block: [full path of its instances]} for everything below the parent"""
    out = {} if out is None else out
    for b, insts in KIDS.get(parent, {}).items():
        for c in (at + i for i in insts):
            if not (leave and re.fullmatch(leave, c)):
                out.setdefault(b, []).append(c)
                cells(b, leave, c + "/", out)
    return out


def prepare(blocks):
    """Copies of the checkpoints for linking, in link/parts: every submodule gets the block's name as a prefix, since
    blocks contain different versions of the same submodule (sync_fifo). One Vivado for all that are out of date."""
    d = OUT / "link" / "parts"
    d.mkdir(parents=True, exist_ok=True)
    old = [b for b in blocks if not (d / f"{b}.dcp").exists()
           or (d / f"{b}.dcp").stat().st_mtime < (OUT / b / f"{b}.dcp").stat().st_mtime]
    if not old:
        return ""
    return batch(d, "parts", f"""set_param general.maxThreads 1
foreach b {{{" ".join(old)}}} {{
  open_checkpoint {OUT}/$b/$b.dcp
  check_timing -file $b.check.rpt
  report_timing_summary -no_header -max_paths 1 -file $b.summary.rpt
  reset_timing
  rename_ref -prefix_all ${{b}}__
  write_checkpoint -force $b.dcp
  close_project
}}
""")[1]


def link_script(group):
    """The parent with its children's checkpoints in place of the black boxes, and the timing of the whole."""
    root, leave = LINKS[group]
    clk = "ap_clk" if root == "accel_u250" else "clk"
    kids = "\n".join(f"read_checkpoint {OUT / 'link' / 'parts' / b}.dcp\nset_property SCOPED_TO_CELLS "
                     f"{{{' '.join(c)}}} [get_files {b}.dcp]" for b, c in cells(root, leave).items())
    timing = "" if group in NO_TIMING else """report_timing -max_paths 10 -file timing.rpt
set p [get_timing_paths -max_paths 1]
puts "OOC_WNS [get_property SLACK $p]"
puts "OOC_PATH [get_property STARTPOINT_PIN $p] -> [get_property ENDPOINT_PIN $p]"
foreach p [get_timing_paths -max_paths 3000 -slack_lesser_than 0.7] {
  puts "OOC_NEAR [get_property SLACK $p] [get_property STARTPOINT_PIN $p] [get_property ENDPOINT_PIN $p]"
}
report_high_fanout_nets -timing -max_nets 40 -file fanout.rpt
"""
    return f"""set_param general.maxThreads 1
create_project -in_memory -part {PART}
read_checkpoint {OUT / root / root}.dcp
{kids}
link_design -top {BLOCKS[root][0]} -part {PART} -mode out_of_context
reset_timing
create_clock -name clk -period {PERIOD} [get_ports {clk}]
puts "OOC_LEFT [llength [get_cells -quiet -hierarchical -filter {{IS_BLACKBOX}}]] black boxes left"
report_utilization -file util.rpt
{timing}"""


def link(group):
    if N != 4:
        sys.exit("--link: only for the 4-channel design")
    d = OUT / "link" / group
    d.mkdir(parents=True, exist_ok=True)
    print(f"link {group:6s} running, {meminfo('MemAvailable')} MB available ...", end=" ", flush=True)
    t0 = time.time()
    err = prepare([LINKS[group][0], *cells(*LINKS[group])])
    log, err = ("", err) if err else batch(d, "report", link_script(group))
    get = lambda k: (re.search(rf"^OOC_{k} (.*)", log, re.M) or [0, ""])[1]                            # noqa: E731
    mins = f"{(time.time() - t0) / 60:.1f} min"
    if err and not get("WNS"):
        print(f"FAILED after {mins}: {err}")
        return False
    util = (d / "util.rpt").read_text()
    n = {k: re.search(rf"^\|\s*{v}\*?\s*\|\s*([\d.]+)", util, re.M).group(1) for k, v in ROWS.items()}
    print(f"done in {mins}, {get('LEFT')}\n    " + ", ".join(f"{k} {v}" for k, v in n.items()))
    if group in NO_TIMING:
        return get("LEFT").startswith("0 ")
    print(f"    WNS {get('WNS')} ns: {get('PATH')}" + (f"\n    later reports missing: {err}" if err else ""))
    # the tightest connections, one line per pair of registers (bits, lanes and copies taken together)
    near = {}
    for sl, a, b in re.findall(r"^OOC_NEAR (\S+) (\S+) (\S+)", log, re.M):
        key = " -> ".join(re.sub(r"\d+", "#", x.rsplit("/", 1)[0]) for x in (a, b))
        near[key] = min(float(sl), near.get(key, 9))
    for k, v in sorted(near.items(), key=lambda x: x[1])[:12]:
        print(f"      {v:6.3f}  {k}")
    return float(get("WNS")) >= 0


def checks():
    """Per block, from prepare(): the clock reaches every register, nothing loops, the RAMs' minimum pulse width."""
    bad = 0
    for f in sorted((OUT / "link" / "parts").glob("*.summary.rpt")):
        b = f.name.split(".")[0]
        chk = (f.parent / f"{b}.check.rpt").read_text()
        n = {k: int(re.search(rf"checking {k} \((\d+)\)", chk).group(1))
             for k in ("no_clock", "constant_clock", "unconstrained_internal_endpoints", "multiple_clock", "loops",
                       "latch_loops")}
        row = re.search(r"WPWS\(ns\).*\n[ -]+\n(.*)", f.read_text()).group(1).split()
        ok = not any(n.values()) and float(row[0]) >= 0 and float(row[8]) >= 0
        bad += not ok
        print(f"{b:15s} {'ok ' if ok else 'BAD'} WNS {row[0]:>6s}  late {row[2]:>3s} of {row[3]:>6s}  pulse width {row[8]:>6s}"
              + "".join(f"  {k} {v}" for k, v in n.items() if v))
    return not bad


def fresh(block):
    r = where(block) / "result.json"
    own, boxes = sources(block)
    return r.exists() and all(f.stat().st_mtime < r.stat().st_mtime for f in own + boxes)


def report():
    print(f"\n{'block':15s} {'x':>2s} " + " ".join(f"{k:>9s}" for k in ROWS) + f" {'WNS ns':>8s} {'est. MHz':>8s}"
          f" {'in':>6s} {'out':>6s} {'thru':>6s}")
    total, avail, missing = dict.fromkeys(ROWS, 0.0), {}, []
    for b, (_, n, _, _, _) in BLOCKS.items():
        f = where(b) / "result.json"
        if not f.exists():
            missing.append(b)
            print(f"{b:15s} {n:2d}  (no result)")
            continue
        r = json.loads(f.read_text())
        for k in ROWS:
            total[k] += n * r[k]
            avail[k] = r[k + "_avail"] or avail.get(k)
        t = "" if r["wns"] is None else f"{r['wns']:8.3f} {1000 / (PERIOD - r['wns']):8.0f}"
        t = f"{t:17s} " + " ".join(f"{r[k]:6.2f}" if r.get(k) is not None else f"{'-':>6s}" for k in ("IN", "OUT", "THRU"))
        print(f"{b:15s} {n:2d} " + " ".join(f"{r[k]:9g}" for k in ROWS) + f" {t}" + ("" if fresh(b) else "  STALE"))
    print(f"{'sum(x * block)':18s} " + " ".join(f"{total[k]:9g}" for k in ROWS))
    print(f"{'% of the U250':18s} " + " ".join(f"{100 * total[k] / avail[k]:8.1f}%" if avail.get(k) else f"{'?':>9s}"
                                                for k in ROWS))
    if missing:
        print(f"INCOMPLETE: the sum lacks {', '.join(missing)}")


def main():
    args = sys.argv[1:]
    ok = True
    if args[:1] == ["--link"]:
        bad = [a for a in args[1:] if a not in LINKS]
        if bad:
            sys.exit(f"unknown group: {', '.join(bad)}\ngroups: {' '.join(LINKS)}")
        for g in args[1:] or LINKS:
            ok &= link(g)
        ok &= checks()
        sys.exit(not ok)
    if args[:1] == ["--rereport"]:
        for b in args[1:] or [b for b in BLOCKS if (where(b) / "result.json").exists()]:
            ok &= rereport(b)
    elif args != ["--report"]:
        bad = [a for a in args if a not in BLOCKS]
        if bad:
            sys.exit(f"unknown block: {', '.join(bad)}\nblocks: {' '.join(BLOCKS)}")
        for b in args or [b for b in BLOCKS if not fresh(b)]:
            ok &= run(b)
    report()
    sys.exit(not ok)


if __name__ == "__main__":
    main()
