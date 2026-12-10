#!/bin/sh
# Estimate ARM926 cycles for one run of an armel binary under qemu-arm.
# usage: tools/perf/trace.sh OUTPREFIX ./moonstt -T -m model clip.wav
# writes OUTPREFIX.tb (per-block costs) and prints the totals.
# Needs qemu-arm (qemu-user) and tools/perf/tbcount (cc -O2 -o tbcount tbcount.c).
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=$1
shift
fifo=$(mktemp -u /tmp/moonstt-trace.XXXXXX)
mkfifo -m 600 "$fifo"
"$here/tbcount" < "$fifo" > "$out.tb" 2> "$out.tot" &
pid=$!
qemu-arm -d in_asm,exec,nochain -D "$fifo" "$@"
wait $pid
rm -f "$fifo"
cat "$out.tot"
