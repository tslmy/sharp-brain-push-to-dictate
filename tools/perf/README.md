# Estimating ARM926 speed without the device

These tools estimate how long `moonstt` takes on the i.MX28 (ARM926EJ-S,
454 MHz) from a PC. They are for comparing two builds, not for absolute
numbers: always confirm a win on the device with `moonstt -v`.

## How it works

1. **Core cycles.** `trace.sh` runs the armel binary under `qemu-arm` with
   `-d in_asm,exec,nochain`, which logs every translated block and every block
   executed. `tbcount` costs each block once with a static ARM926EJ-S pipeline
   model (issue cycles per instruction class; a 1-cycle interlock when a load
   or SMLAxy result is used by the next instruction; MUL/MLA 2 cycles; LDM/STM
   one cycle per register; +2 cycles for the branch that ends the block) and
   multiplies by the execution count. Soft-float library calls are ARM code,
   so they are counted like everything else.
2. **Memory stalls.** Count D-cache read misses with cachegrind configured
   like the ARM926 (16 KB, 4-way, 32-byte lines) on the PC build, which runs
   the same code paths with the same data layout:

   ```sh
   valgrind --tool=cachegrind --cache-sim=yes --D1=16384,4,32 --I1=16384,4,32 \
       --LL=8388608,16,64 ./src/moonstt -T -m model clip.wav
   ```

3. **Estimate** = core cycles + 70 x D1 read misses, divided by 454 MHz.
   The 70-cycle miss penalty is the value that makes the original engine match
   the README's measured real-time factor (about 5.1 on a 4.8 s clip); it is
   plausible for DDR2 behind a 454 MHz core, but it is a fit, not a datasheet
   number.

## Usage

```sh
sudo apt install qemu-user gcc-arm-linux-gnueabi valgrind
cc -O2 -o tools/perf/tbcount tools/perf/tbcount.c
make all                                    # armel build in src/
tools/perf/trace.sh /tmp/run src/moonstt -T -m model clip.wav
python3 tools/perf/agg.py src/moonstt /tmp/run.tb     # per-function cycles
```

A 5 s clip takes 10 to 20 minutes to trace (the log is tens of GB, streamed
through a pipe). `MOONSTT_DUMP_ENC=file` makes `moonstt` write the encoder
output, so two builds can be checked for bit-identical results quickly.

## Limits

- No I-cache, TLB or write-buffer model; no page-fault cost for the
  memory-mapped model.
- The interlock model is per block from a clean state; it misses stalls across
  block boundaries.
- Cache behaviour comes from the x86-64 build: same algorithm and arrays,
  but pointer-sized data differs slightly.
