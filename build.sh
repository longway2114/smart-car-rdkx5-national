#!/usr/bin/env bash
set -eo pipefail

version_root="$(cd "$(dirname "$0")" && pwd)"
source /opt/tros/humble/setup.bash
export MAKEFLAGS="${MAKEFLAGS:--j2}"

(
  cd "$version_root/car_ws"
  colcon build --base-paths src --packages-up-to turn_on_wheeltec_robot --executor sequential
)
source "$version_root/car_ws/install/local_setup.bash"
(
  cd "$version_root"
  colcon build --base-paths src --packages-select line_follower --executor sequential
)
