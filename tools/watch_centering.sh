#!/usr/bin/env bash
# Watch the PID lane-centering tests in a window, one test at a time.
#
#   tools/watch_centering.sh            # all of them, press Enter between runs
#   tools/watch_centering.sh 60.0       # only tests whose id contains "60.0"
#
# Each test runs in its own process on the GPU (native Wayland when available).
cd "$(dirname "$0")/.." || exit 1

PYTHON=.venv/bin/python
[ -x "$PYTHON" ] || PYTHON=python

TESTS=(
  "tests/controller/test_pid_fundamentals.py::test_pid_centering_no_oscillation"
  "tests/controller/test_pid_fundamentals.py::test_pid_centering_at_speed_no_oscillation[10.0]"
  "tests/controller/test_pid_fundamentals.py::test_pid_centering_at_speed_no_oscillation[25.0]"
  "tests/controller/test_pid_fundamentals.py::test_pid_centering_at_speed_no_oscillation[40.0]"
  "tests/controller/test_pid_fundamentals.py::test_pid_centering_at_speed_no_oscillation[60.0]"
  "tests/controller/test_controller.py::test_pid_recenters_from_lateral_offsets[1.0]"
  "tests/controller/test_controller.py::test_pid_recenters_from_lateral_offsets[-1.0]"
  "tests/controller/test_controller.py::test_pid_recenters_from_lateral_offsets[3.0]"
  "tests/controller/test_controller.py::test_pid_recenters_from_lateral_offsets[-3.0]"
)

if [ -n "$WAYLAND_DISPLAY" ] && [ -z "$SDL_VIDEODRIVER" ]; then
  export SDL_VIDEODRIVER=wayland
fi

for test_id in "${TESTS[@]}"; do
  if [ -n "$1" ] && [[ "$test_id" != *"$1"* ]]; then
    continue
  fi
  echo
  echo "=== $test_id"
  VISUALIZE=1 "$PYTHON" -m pytest -q -n 0 -s "$test_id" 2>&1 | grep -E "centering|mph:|passed|failed|^E  "
  if [ -t 0 ]; then
    read -r -p "Press Enter for the next test (Ctrl-C to stop)... "
  fi
done
