#!/bin/bash
# Run every example (seed 1) and check each saved stage, reopened from the file alone: in Isaac Sim (PhysX, the loader
# `python -m generator_jukebox.isaac --headless`) where PYTHON has Isaac Sim, the engine the examples then run on;
# with MuJoCo rebuilt from the file elsewhere.
#   PHYSICL_API_KEY=... ./run_all.sh OUT_DIR [PYTHON]        (PHYSICL_API_URL: the hosted API by default)
# One shared asset cache in OUT_DIR/assets. One line per example in OUT_DIR/summary.txt, FAILED first on a line that
# failed. Exits with the number of examples that failed: the script's own exit code (it fails when fewer items than
# its MIN_PASSED pass check()), no stage saved, or a saved stage that does not stay at rest (MAX_DRIFT, metres).
# Examples are named by group and file (4_scenes/02_conveyor_line.py: 4_scenes__02_conveyor_line).
#   SKIP="4_scenes__02_conveyor_line" ./run_all.sh ...   leaves examples out (default: the robots/ scripts, which open
#   a saved scene instead of taking a seed)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); J=$(cd "$HERE/../.." && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd); PY=${2:-python}
SKIP=${SKIP-robots__franka_letter_cups robots__franka_goods_to_person}; MAX_DRIFT=${MAX_DRIFT:-0.05}
export PYTHONPATH="$J/src${PYTHONPATH:+:$PYTHONPATH}"
ISAAC=0; "$PY" -c "import isaacsim" 2>/dev/null && ISAAC=1                # the stage check on the examples' engine
mkdir -p "$OUT/assets"; : > "$OUT/summary.txt"; failed=0
echo "stage check: $([ $ISAAC = 1 ] && echo "Isaac Sim (PhysX)" || echo MuJoCo)" | tee -a "$OUT/summary.txt"
for f in $(find "$J/examples" -name "*.py" | sort); do
  r=${f#"$J/examples/"}; r=${r%.py}; n=${r//\//__}
  case " $SKIP " in *" $n "*) echo "$n | skipped" | tee -a "$OUT/summary.txt"; continue;; esac
  args="1"; [ "$n" = 3_composing__02_bins_from_registry ] && args="--seed 1"           # every script takes the seed first, but this one
  d="$OUT/$n"; mkdir -p "$d"; ln -sfn "$OUT/assets" "$d/physicl-assets"; cd "$d" || exit 1
  touch .started; t0=$(date +%s); "$PY" "$f" $args > run.log 2>&1; rc=$?; dt=$(( $(date +%s) - t0 ))
  chk=$(grep -o "place: check: [0-9]* passed.*" run.log | tail -1 | sed "s/^place: //")
  stage=$(find . -name "*.usda" -newer .started -not -path "./assets/*" -not -path "*/assets/*" -not -path "./physicl-assets/*" | head -1)
  bad=""; [ $rc -ne 0 ] && bad="exit $rc"
  if [ -n "$stage" ]; then
    if [ $ISAAC = 1 ]; then
      "$PY" -m generator_jukebox.isaac "$stage" --headless --seconds 2 --max-drift "$MAX_DRIFT" > stage_check.out 2> stage_check.err; crc=$?
      res=$("$PY" -c "import json
d=json.loads([l for l in open('stage_check.out') if l.startswith('JUKEBOX-ISAAC ')][-1].split(' ', 1)[1]); m=d['drift_m']
print(f\"Isaac Sim (PhysX): bodies {d['rigid_bodies']}, drift max {m['max']*1000:.1f} mm, median {m['median']*1000:.1f} mm, over 2 cm {len(m['over_2cm'])}\")" 2>/dev/null \
            || echo "the stage check crashed: $(tail -1 stage_check.err)")
    else
      "$PY" "$HERE/check_stage_mujoco.py" "$stage" 2 --max-drift "$MAX_DRIFT" > stage_check.json 2> stage_check.err; crc=$?
      res=$("$PY" -c "import json,sys
d=json.load(open('stage_check.json')); print(f\"MuJoCo: parts {d['total_parts']}, bodies {d['bodies']}, not reproducible {d['not_reproducible_count']}, drift max {d['drift_max']*1000:.1f} mm, median {d['drift_median']*1000:.1f} mm, over 2 cm {len(d['over_2cm'])}\")" 2>/dev/null \
            || echo "the stage check crashed: $(tail -1 stage_check.err)")
    fi
    [ $crc -ne 0 ] && bad="${bad:+$bad, }stage not at rest or not read back"
  else res="no stage written"; bad="${bad:+$bad, }no stage"; fi
  [ -n "$bad" ] && failed=$((failed + 1))
  echo "${bad:+FAILED ($bad) | }$n | exit $rc | ${dt}s | ${chk:-no check} | stage read back: $res" | tee -a "$OUT/summary.txt"
done
echo "$failed failed" | tee -a "$OUT/summary.txt"
exit $failed
