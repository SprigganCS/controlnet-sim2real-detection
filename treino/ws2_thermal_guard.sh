#!/usr/bin/env bash
set -euo pipefail

PGID_FILE="/home/andre/workspace_uda/tmp/ws2_city_sd.pgid"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="/home/andre/workspace_uda/logs/ws2_thermal_guard_${TS}.log"

GPU_PAUSE=74
GPU_RESUME=64
GPU_ABORT=82
CPU_PAUSE=78
CPU_RESUME=68
POLL_SEC=15
HOT_NEEDED=2
ABORT_NEEDED=2

mkdir -p /home/andre/workspace_uda/logs /home/andre/workspace_uda/tmp

log_msg() {
  echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] $*" >> "$LOG_FILE"
}

TARGET_PGID=""
for _ in $(seq 1 30); do
  if [ -s "$PGID_FILE" ]; then
    TARGET_PGID="$(tr -d '[:space:]' < "$PGID_FILE")"
    if [ -n "$TARGET_PGID" ]; then
      break
    fi
  fi
  sleep 1
done

if [ -z "$TARGET_PGID" ]; then
  log_msg "ERROR: PGID file not found or empty after 30s: $PGID_FILE"
  exit 1
fi

SELF_PGID="$(ps -o pgid= -p $$ | tr -d ' ')"
PAUSED=0
pause_count=0
total_paused_sec=0
pause_start=0
hot_cnt=0
abort_cnt=0
cycle=0

validate_pgid() {
  if ! [[ "$TARGET_PGID" =~ ^[0-9]+$ ]] || [ "$TARGET_PGID" -le 1 ] || [ "$TARGET_PGID" = "$SELF_PGID" ]; then
    log_msg "ERROR: Invalid TARGET_PGID=${TARGET_PGID} (SELF_PGID=${SELF_PGID})"
    return 1
  fi

  local grp_info
  grp_info="$(ps -eo pid=,pgid=,user:32=,args= | awk -v t="$TARGET_PGID" '$2 == t { print $0 }')"
  if [ -z "$grp_info" ]; then
    return 2
  fi

  local non_andre
  non_andre="$(printf '%s\n' "$grp_info" | awk '$3 != "andre" { print $0 }')"
  if [ -n "$non_andre" ]; then
    log_msg "ERROR: Process in PGID=${TARGET_PGID} not owned by andre: ${non_andre}"
    return 1
  fi

  if ! printf '%s\n' "$grp_info" | grep -qE 'uda_train\.py|run_ws2_city_sd_queue\.sh'; then
    log_msg "ERROR: PGID=${TARGET_PGID} has no uda_train.py or run_ws2_city_sd_queue.sh (possible PGID reuse)"
    return 1
  fi

  return 0
}

wait_checkpoint_closed() {
  local pids pid fd target
  for _ in $(seq 1 15); do
    local open_ckpt=0
    pids="$(ps -eo pid=,pgid= | awk -v t="$TARGET_PGID" '$2 == t { print $1 }')"
    for pid in $pids; do
      for fd in /proc/"$pid"/fd/*; do
        [ -L "$fd" ] || continue
        target="$(readlink "$fd" 2>/dev/null || true)"
        case "$target" in
          *last.pt|*best.pt)
            open_ckpt=1
            break
            ;;
        esac
      done
      [ "$open_ckpt" -eq 1 ] && break
    done
    if [ "$open_ckpt" -eq 0 ]; then
      return 0
    fi
    log_msg "Waiting for checkpoint write (last.pt/best.pt) to close before SIGTERM..."
    sleep 1
  done
}

cleanup() {
  if [ "$PAUSED" -eq 1 ]; then
    set +e
    validate_pgid
    local rc=$?
    if [ "$rc" -eq 0 ]; then
      kill -CONT -- "-${TARGET_PGID}" 2>/dev/null || true
      log_msg "CLEANUP: Sent SIGCONT to PGID=${TARGET_PGID} on guard exit."
    fi
  fi
}

trap cleanup EXIT INT TERM HUP

log_msg "GUARD STARTED PID=$$ SELF_PGID=${SELF_PGID} TARGET_PGID=${TARGET_PGID}"
log_msg "THRESHOLDS: GPU pause>=${GPU_PAUSE}C resume<=${GPU_RESUME}C abort>=${GPU_ABORT}C | CPU pause>=${CPU_PAUSE}C resume<=${CPU_RESUME}C | poll=${POLL_SEC}s"
log_msg "MANUAL RESUME CMD: kill -CONT -- -${TARGET_PGID}"

read_cpu_max_temp() {
  local max_c=-1 z ztype raw_t c_t
  for z in /sys/class/thermal/thermal_zone*; do
    [ -r "${z}/type" ] && [ -r "${z}/temp" ] || continue
    ztype="$(cat "${z}/type" 2>/dev/null || true)"
    if [ "$ztype" = "x86_pkg_temp" ]; then
      raw_t="$(cat "${z}/temp" 2>/dev/null || true)"
      if [[ "$raw_t" =~ ^[0-9]+$ ]]; then
        c_t=$((raw_t / 1000))
        if [ "$c_t" -gt "$max_c" ]; then
          max_c="$c_t"
        fi
      fi
    fi
  done
  echo "$max_c"
}

while true; do
  set +e
  validate_pgid
  vrc=$?
  set -e

  if [ "$vrc" -eq 2 ]; then
    log_msg "QUEUE FINISHED (no processes in PGID=${TARGET_PGID}). pause_count=${pause_count} total_paused_sec=${total_paused_sec}"
    exit 0
  elif [ "$vrc" -eq 1 ]; then
    log_msg "PGID validation failed; guard exiting safely."
    exit 1
  fi

  smi_line="$(nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu,clocks_throttle_reasons.hw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  IFS=',' read -r gpu_temp_raw gpu_pwr_raw gpu_mem_raw gpu_util_raw hw_thr_raw <<< "$smi_line"

  gpu_temp="$(echo "${gpu_temp_raw:-}" | tr -d '[:space:]')"
  gpu_pwr="$(echo "${gpu_pwr_raw:-}" | tr -d '[:space:]')"
  gpu_mem="$(echo "${gpu_mem_raw:-}" | tr -d '[:space:]')"
  gpu_util="$(echo "${gpu_util_raw:-}" | tr -d '[:space:]')"
  hw_thr="$(echo "${hw_thr_raw:-}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"

  if ! [[ "$gpu_temp" =~ ^[0-9]+$ ]]; then
    log_msg "WARN: Invalid nvidia-smi reading ('${smi_line}'). Maintaining state PAUSED=${PAUSED}."
    sleep "$POLL_SEC"
    continue
  fi

  cpu_temp="$(read_cpu_max_temp)"
  if ! [[ "$cpu_temp" =~ ^[0-9]+$ ]]; then
    log_msg "WARN: Invalid CPU thermal_zone reading ('${cpu_temp}'). Maintaining state PAUSED=${PAUSED}."
    sleep "$POLL_SEC"
    continue
  fi

  cycle=$((cycle + 1))

  if [ "$gpu_temp" -ge "$GPU_ABORT" ]; then
    abort_cnt=$((abort_cnt + 1))
    log_msg "CRITICAL: GPU=${gpu_temp}C >= ${GPU_ABORT}C (abort_cnt=${abort_cnt}/${ABORT_NEEDED}, PAUSED=${PAUSED})"
    if [ "$abort_cnt" -ge "$ABORT_NEEDED" ]; then
      wait_checkpoint_closed
      kill -TERM -- "-${TARGET_PGID}" 2>/dev/null || true
      kill -CONT -- "-${TARGET_PGID}" 2>/dev/null || true
      PAUSED=0
      log_msg "EMERGENCY ABORT: Sent SIGTERM + SIGCONT to PGID=${TARGET_PGID} due to GPU=${gpu_temp}C >= ${GPU_ABORT}C."
      exit 1
    fi
  else
    abort_cnt=0
  fi

  if [ "$PAUSED" -eq 0 ]; then
    if [ "$hw_thr" = "Active" ]; then
      kill -STOP -- "-${TARGET_PGID}"
      PAUSED=1
      pause_start="$(date +%s)"
      pause_count=$((pause_count + 1))
      hot_cnt=0
      log_msg "PAUSED (hw_thermal_slowdown=Active): GPU=${gpu_temp}C PWR=${gpu_pwr}W MEM=${gpu_mem}MiB UTIL=${gpu_util}% CPU=${cpu_temp}C pause_count=${pause_count}"
    elif [ "$gpu_temp" -ge "$GPU_PAUSE" ] || [ "$cpu_temp" -ge "$CPU_PAUSE" ]; then
      hot_cnt=$((hot_cnt + 1))
      log_msg "HOT (${hot_cnt}/${HOT_NEEDED}): GPU=${gpu_temp}C PWR=${gpu_pwr}W MEM=${gpu_mem}MiB UTIL=${gpu_util}% CPU=${cpu_temp}C"
      if [ "$hot_cnt" -ge "$HOT_NEEDED" ]; then
        kill -STOP -- "-${TARGET_PGID}"
        PAUSED=1
        pause_start="$(date +%s)"
        pause_count=$((pause_count + 1))
        hot_cnt=0
        log_msg "PAUSED (temp): GPU=${gpu_temp}C PWR=${gpu_pwr}W MEM=${gpu_mem}MiB UTIL=${gpu_util}% CPU=${cpu_temp}C pause_count=${pause_count}"
      fi
    else
      hot_cnt=0
      if [ $((cycle % 4)) -eq 1 ]; then
        log_msg "OK: GPU=${gpu_temp}C PWR=${gpu_pwr}W MEM=${gpu_mem}MiB UTIL=${gpu_util}% CPU=${cpu_temp}C hw_thr=${hw_thr}"
      fi
    fi
  else
    if [ "$gpu_temp" -le "$GPU_RESUME" ] && [ "$cpu_temp" -le "$CPU_RESUME" ] && [ "$hw_thr" != "Active" ]; then
      kill -CONT -- "-${TARGET_PGID}"
      PAUSED=0
      hot_cnt=0
      now_ts="$(date +%s)"
      dur=$((now_ts - pause_start))
      total_paused_sec=$((total_paused_sec + dur))
      log_msg "RESUMED: GPU=${gpu_temp}C CPU=${cpu_temp}C pause_dur=${dur}s total_paused_sec=${total_paused_sec}"
    else
      if [ $((cycle % 4)) -eq 0 ]; then
        log_msg "COOLING (PAUSED): GPU=${gpu_temp}C CPU=${cpu_temp}C hw_thr=${hw_thr}"
      fi
    fi
  fi

  sleep "$POLL_SEC"
done
