#!/usr/bin/env bash
# Run one measurement command under the background conditions of docs/METHODOLOGY.md §4.1
# that need no root: WiFi off for the duration (turned back on afterwards, also after Ctrl-C,
# if it was on) and suspend/idle actions blocked. The frequency lock stays separate (sudo):
# lock once before the measurements, restore once after.
#   scripts/measure.sh ./experiments/search.sh v6
#   ONLY=freq scripts/measure.sh bash scripts/prelim/run.sh
set -uo pipefail
if (( $# == 0 )); then
    echo "usage: scripts/measure.sh COMMAND [ARGS...]" >&2
    exit 2
fi
if [[ -z ${MEASURE_INHIBITED:-} ]] && command -v systemd-inhibit >/dev/null; then
    MEASURE_INHIBITED=1 exec systemd-inhibit --what=sleep:idle --why="cpu-sgemm measurement" \
        --mode=block bash "$0" "$@"
fi

wifi_was=
command -v nmcli >/dev/null && wifi_was=$(LC_ALL=C nmcli -t -f WIFI radio 2>/dev/null)
restore() {
    [[ $wifi_was == enabled ]] || return 0
    if nmcli radio wifi on; then echo "measure: WiFi back on" >&2
    else echo "measure: could not turn WiFi back on: nmcli radio wifi on" >&2; fi
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ $wifi_was == enabled ]]; then
    nmcli radio wifi off || { echo "measure: could not turn WiFi off" >&2; exit 1; }
    echo "measure: WiFi off until the command ends" >&2
    sleep 5  # let the driver's interrupt and kernel worker stop
fi
"$@"
rc=$?
echo "measure: exit code $rc (frequency still locked: sudo ./scripts/restore_env.sh when finished)" >&2
exit $rc
