"""Encoder fidelity: SNR of moonstt's encoder output against the float model's.

A finer accuracy signal than transcripts (which flip on near-ties): every
quantisation change shows up here, in dB.  Needs <clip>.enc from mkencref.py.

usage: encsnr.py <moonstt-binary> <model-dir> <clips-dir>     (prefix qemu-arm via MOONSTT_RUN)
"""
import glob, os, subprocess, sys, tempfile
import numpy as np

binp, mdir, cdir = sys.argv[1:4]
pre = os.environ.get("MOONSTT_RUN", "").split()
res = {}
for enc in sorted(glob.glob(os.path.join(cdir, "*.enc"))):
    wav = enc[:-4] + ".wav"
    with tempfile.NamedTemporaryFile(suffix=".bin") as t:
        subprocess.run(pre + [binp, "-T", "-m", mdir, wav], env=dict(os.environ, MOONSTT_DUMP_ENC=t.name),
                       capture_output=True, check=True)
        b = np.fromfile(t.name, "<f4")
    a = np.fromfile(enc, "<f4")
    if a.size != b.size:
        print(os.path.basename(wav), "frame count differs")
        continue
    res[os.path.basename(wav)] = 10 * np.log10(np.sum(a * a) / np.sum((a - b) ** 2))
for n, v in res.items():
    print(f"{n:24s} {v:6.2f} dB")
v = list(res.values())
print(f"mean {np.mean(v):.2f} dB   min {np.min(v):.2f} dB   ({len(v)} clips)")
