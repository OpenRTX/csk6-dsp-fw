#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 EA5JQP
# Read npu_bench's results over SWD (Data RAM 1, AP 0x28060000) and print them.
set -euo pipefail
JLINK=${JLINK:-/opt/SEGGER/JLink/JLinkExe}
CMD=$(mktemp); OUT=$(mktemp); trap 'rm -f "$CMD" "$OUT"' EXIT
printf 'exec DisableAutoUpdateFW\nconnect\nmem32 0x28060000, 400\nqc\n' > "$CMD"
"$JLINK" -device Cortex-M33 -if SWD -speed 4000 -autoconnect 1 -nogui 1 -CommandFile "$CMD" \
    </dev/null 2>&1 | grep '^2806' > "$OUT"
python3 - "$OUT" <<'PY'
import sys
w = []
for line in open(sys.argv[1]):
    w += [int(x, 16) for x in line.split('=')[1].split()]
names = {1: 'NPU A i32', 2: 'NPU B i32', 3: 'NPU A i8', 4: 'NPU B i8', 5: 'NPU B int4w',
         6: 'HiFi4 DRAM1', 7: 'HiFi4 PSRAM', 8: 'C int8', 9: 'C float', 10: 'NPU call',
         11: 'SUB NPU A', 12: 'SUB NPU B', 13: 'SUB HiFi4', 14: 'SUB HiFi4 PSRAM',
         15: 'NPU W in PSRAM', 16: 'NPU W @+192K', 17: 'NPU gru1 split4'}
if w[0] != 0x4E50424E:
    sys.exit("no results (magic %08x)" % w[0])
print("CP %d Hz, NPU %d Hz, %d records" % (w[1], w[2], w[3]))
for i in range(w[3]):
    r = w[4 + i * 8:12 + i * 8]
    if len(r) < 8:
        break
    t, layer = r[0] >> 8, r[0] & 0xFF
    macs = r[1] if t in (11, 12, 13, 14) else r[1] * r[2]
    ret = r[5] - (1 << 32) if r[5] & 0x80000000 else r[5]
    print("%-16s L%-2d N%-6d K%-4d first %8d min %8d  MAC/cycle %6.2f  ret %d  wrong %d/%d"
          % (names.get(t, t), layer, r[1], r[2], r[3], r[4], macs / max(r[4], 1), ret, r[6], r[7]))
PY
