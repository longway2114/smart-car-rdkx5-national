#!/usr/bin/env bash
# Combined cone guidance and delayed digit bias field test.
set -eo pipefail

version_root="$(cd "$(dirname "$0")" && pwd)"
control_bin="$version_root/install/line_follower/lib/line_follower"
params="$version_root/src/line_follower/config/line_follower_params.yaml"

if [[ ! -t 0 ]]; then
  echo "请在小车终端运行，远程运行请给 ssh 加 -t。"
  exit 1
fi

exec 9>"$version_root/run.lock"
if ! flock -n 9; then
  echo "这套程序已经运行。"
  exit 1
fi

# 现场黄线总数包含终点黄线。也可用启动参数或环境变量指定。
if (( $# > 1 )); then
  echo "用法：bash $0 [黄线总数]" >&2
  exit 1
fi

yellow_count="${1:-${YELLOW_PERMANENT_COUNT:-}}"
if [[ -z "$yellow_count" ]]; then
  default_yellow_count="$(awk '/^[[:space:]]*yellow_permanent_count:/ {print $2; exit}' "$params")"
  if [[ ! "$default_yellow_count" =~ ^([1-9]|1[0-9]|20)$ ]]; then
    echo "配置中的黄线总数必须是 1 到 20 的整数。" >&2
    exit 1
  fi
  while true; do
    read -r -p "请输入本场黄线总数（含终点，回车默认 ${default_yellow_count}）: " yellow_count || exit 1
    yellow_count="${yellow_count:-$default_yellow_count}"
    if [[ "$yellow_count" =~ ^([1-9]|1[0-9]|20)$ ]]; then
      break
    fi
    echo "请输入 1 到 20 的整数。"
  done
elif [[ ! "$yellow_count" =~ ^([1-9]|1[0-9]|20)$ ]]; then
  echo "黄线总数必须是 1 到 20 的整数。" >&2
  exit 1
fi

set +u
source /opt/tros/humble/setup.bash
source "$version_root/car_ws/install/local_setup.bash"
source "$version_root/install/local_setup.bash"
set -u
export ROS_LOCALHOST_ONLY=1
export PYTHONUNBUFFERED=1

if [[ "$(ros2 pkg prefix line_follower)" != "$version_root/install/line_follower" ]]; then
  echo "巡线工作空间定位错误：$(ros2 pkg prefix line_follower)"
  exit 1
fi

for device in /dev/video0 /dev/wheeltec_controller; do
  if [[ ! -e "$device" ]]; then
    echo "设备不存在 $device"
    exit 1
  fi
  if fuser "$device" >/dev/null 2>&1; then
    echo "设备正被其他程序占用，请先退出正在运行的小车程序或相机程序 $device"
    exit 1
  fi
done

# Default to the field-tested Focus17 v8 weights. Keep explicit model overrides.
default_yolo_model_dir="$version_root/models/focus17_v8"
yolo_model_dir="${YOLO_MODEL_DIR:-$default_yolo_model_dir}"
test -s "$yolo_model_dir/best_modified_yolov8.bin" || {
  echo "找不到 YOLO 模型 $yolo_model_dir/best_modified_yolov8.bin" >&2
  exit 1
}
if [[ "$yolo_model_dir" == "$default_yolo_model_dir" ]]; then
  (cd "$yolo_model_dir" && sha256sum -c SHA256SUMS)
  if [[ "$(tr -d '[:space:]' < "$yolo_model_dir/out.list")" != '12345678' ]]; then
    echo "focus17_v8 模型类别顺序应为 1 到 8" >&2
    exit 1
  fi
fi

log_dir="$version_root/runs/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$log_dir"

# 只更新本次运行的参数快照。
runtime_params="$log_dir/runtime_params.yaml"
cp "$params" "$runtime_params"
sed -i -E "s/^([[:space:]]*yellow_permanent_count:[[:space:]]*)[0-9]+/\1${yellow_count}/" "$runtime_params"

child_pids=()
driver_pid=""

cleanup() {
  result=$?
  trap - EXIT
  trap '' INT TERM HUP
  for pid in "${child_pids[@]}"; do
    kill -INT -- "-$pid" 2>/dev/null || true
  done
  sleep 0.5
  for pid in "${child_pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
  if [[ -n "$driver_pid" ]]; then
    timeout 4 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist '{}' >"$log_dir/stop.log" 2>&1 || true
    kill -INT -- "-$driver_pid" 2>/dev/null || true
    sleep 0.5
    kill -TERM -- "-$driver_pid" 2>/dev/null || true
  fi
  sleep 0.3
  for pid in "${child_pids[@]}" "${driver_pid:-}"; do
    [[ -n "$pid" ]] && kill -KILL -- "-$pid" 2>/dev/null || true
  done
  echo
  echo "程序已结束，日志保存在 $log_dir"
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

start_component() {
  local name="$1"
  shift
  setsid "$@" >"$log_dir/$name.log" 2>&1 </dev/null &
  child_pids+=("$!")
}

echo "启动 V5.3 BonusLock + focus17_v8"
echo "目标速度 0.35 m/s，最大速度 0.45 m/s，本场第 ${yellow_count} 根黄线永久停车。"
echo "运行参数快照：$runtime_params"
echo "日志保存在 $log_dir"

start_component follower ros2 launch line_follower line_follower_with_detection.launch.py "params_file:=$runtime_params"
start_component recorder /usr/bin/python3 "$version_root/tools/record_lap.py" "$log_dir/recording" --seconds 3600 --raw-hz 5 --debug-hz 1
start_component camera /usr/bin/python3 "$version_root/camera/camera.py"

echo "数字识别模型: $yolo_model_dir"
YOLO_MODEL_DIR="$yolo_model_dir" start_component yolo_model /usr/bin/python3 \
  "$version_root/yolo/bpu_yolov8_node.py"

sleep 3

for pid in "${child_pids[@]}"; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "启动进程已退出，请查看日志。"
    tail -n 12 "$log_dir/"*.log
    exit 1
  fi
done

start_component viewer /usr/bin/python3 "$version_root/tools/view_recognition.py"
echo "实时识别页面端口 8082，请使用小车当前的 IP 地址。"

setsid ros2 launch turn_on_wheeltec_robot base_serial.launch.py >"$log_dir/driver.log" 2>&1 </dev/null &
driver_pid="$!"
sleep 2
if ! kill -0 "$driver_pid" 2>/dev/null; then
  cat "$log_dir/driver.log"
  exit 1
fi

echo "按空格开始行驶，再按空格暂停。Ctrl+C 结束。"
"$control_bin/start_toggle_node"
