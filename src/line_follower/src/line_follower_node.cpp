#include "line_follower/line_follower_node.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/point.hpp>
#include <opencv2/imgproc.hpp>
#include <std_msgs/msg/bool.hpp>

namespace
{

struct CurveAssistRuntime
{
  bool reverse_curve_active{false};
  int reverse_confirm_count{0};
  int reverse_clear_count{0};
  bool near_valid{false};
  bool far_valid{false};
  double near_error{0.0};
  double far_error{0.0};
  double curve_level{0.0};
};

CurveAssistRuntime g_curve_assist;

// 红色目标运行时信息。
// 放在 cpp 内部，避免为了这一版修改 line_follower_node.hpp。
struct RedAvoidRuntime
{
  bool valid{false};

  // 横向红色停车线：与红锥分类处理，但两者都需要避障。
  bool red_line_detected{false};
  bool is_red_line{false};
  cv::Rect red_line_bbox_img{};

  // 当前被当作红锥使用的目标。
  cv::Rect bbox_img{};
  cv::Point2d center_img{};
  cv::Point2d bottom_img{};

  double aspect_ratio{0.0};
  double contour_area_ratio{0.0};
  double bottom_ratio{0.0};

  bool in_corridor{false};
  double risk{0.0};
  bool very_close{false};
};

RedAvoidRuntime g_red_avoid;

// 运行过程中短暂丢线时，保持一个低速前进和上一帧转向，
// 避免除黄色停车线之外的情况把车停住。
struct MotionRuntime
{
  bool valid{false};
  double last_linear{0.08};
  double last_yaw{0.0};
};

MotionRuntime g_motion;

// V3h2：里程计实测角速度（rad/s，低通）。图像给的“位置误差”里没有航向速率，
// 出直角弯时车还在转、指令却已经归零，就会切外线。
double g_odom_yaw_prev = 0.0;
double g_odom_yaw_t = -1.0;
double g_odom_yaw_rate = 0.0;
// V3h2b：回正阻尼的“武装”截止时刻。只有真的过了弯才武装。
double g_straighten_armed_until = 0.0;

// ============================================================
// 路尽头右拐运行时状态
//
// 现场问题（2026-11-27 实测）：
//   岔道的直道走到尽头要右拐，但接近拐角时近带/远带都是“满宽全白”，
//   error≈0，控制器一直直走；等到能看见右侧白路时，白色已经跑到画面
//   边缘外，紧接着丢线，丢线分支保持上一帧转向（≈0）继续直行，
//   结果停在墙上或者冲出赛道。
//
// 这里用一个独立状态机接管这一段：
//   IDLE   : 正常巡线；检测“路到头”特征
//   COMMIT : 强制右拐（覆盖巡线输出），直到重新看到有边界的白路
//   SEARCH : 还没重新捕获白路时原地向右找路
//   DONE   : 找路也失败，停车等人工处理（不再盲目前进）
// ============================================================
enum class CornerPhase
{
  IDLE = 0,
  COMMIT,
  SEARCH,
  DONE
};

struct CornerTurnRuntime
{
  CornerPhase phase{CornerPhase::IDLE};
  int road_end_frames{0};
  int reacquire_frames{0};
  double commit_until{0.0};
  double search_until{0.0};
  double cooldown_until{0.0};
  // 最近一次“正前方确实没有白路”的时刻（top_white 很低）。
  // 只有它刚出现过就立刻丢线，才算“丢线是路到头”，避免直道上偶发丢线也去拐弯。
  double last_road_end_time{-1.0e9};
  // 远带从“满宽”突然掉到 0 = 白路在车头前结束（顶部白色占比可能还很高）。
  int far_gone_frames{0};
  bool prev_wide_open{false};
  // 预测式：全白直道上，顶部白色占比突然掉一截 = 前方开始到头。
  // 实测能比“远带塌陷”提前约 1.4 s 触发，给拐弯多留 0.4 m。
  double top_peak{0.0};
  double top_peak_time{-1.0e9};
  int top_drop_frames{0};
  // 本轮拐弯起点：进入 COMMIT 时的航向和时间。
  double commit_start_time{0.0};
  double commit_start_yaw{0.0};
  bool commit_yaw_valid{false};
  int trigger_count{0};
};

// Calibration at 640x480. Ground coordinates are centimeters, right/forward
// from the rear axle. Odometry uses meters, forward/left along the vehicle.
const cv::Matx33d kImageToGround(
  -0.0673857767, -0.00660424712, 23.0817525,
  -0.00129106152, -0.120361215, -6.75431758,
  -0.0000248801759, -0.00623477379, 1.0);
const cv::Matx33d kGroundToImage = kImageToGround.inv();

std::optional<cv::Point2d> image_to_ground(double u, double v)
{
  const auto point = kImageToGround * cv::Vec3d(u, v, 1.0);
  if (point[2] >= -1e-6) return std::nullopt;
  const cv::Point2d ground(point[0] / point[2], point[1] / point[2]);
  return ground.y >= 20.0 && ground.y <= 105.0 ?
    std::optional<cv::Point2d>(ground) : std::nullopt;
}

constexpr double kConeGroundRadius = 10.0;
constexpr double kConeCommitDistance = 70.0;
constexpr double kCorridorHalfWidth = 11.5;  // 9.5 cm measured wheel half-width + 2 cm.
constexpr double kRearClearance = 16.0;  // provisional rear overhang and margin, cm.

// ============================================================
// V3b：锥底单行的“自由宽度”测量
//
// 旧实现只数像素，门槛用 box.width*2.5 反推厘米；而且锥贴到图像边缘时
// 该侧被记成 0 px（11-29 21:45 那轮因此把“看不到”当成“没空间”，锁错侧）。
// 这里改成：像素→厘米用地面标定换算，门槛是固定厘米数，
// 并且把“真的没空间”和“相机看不到”分开。
// ============================================================
struct SideGapPx
{
  int px{0};
  bool hit_image_edge{false};
  bool ok{false};
};

SideGapPx white_gap_px(const cv::Mat & white_row, int x_start, int step)
{
  SideGapPx gap;
  if (white_row.empty() || white_row.cols <= 0 || step == 0) {
    return gap;
  }
  gap.ok = true;
  int dark = 0;
  int x = x_start;
  for (; x >= 0 && x < white_row.cols; x += step) {
    const bool is_white = white_row.at<unsigned char>(0, x) != 0;
    dark = is_white ? 0 : dark + 1;
    if (dark >= 4) {
      break;
    }
    ++gap.px;
  }
  gap.px -= dark;
  if (gap.px < 0) {
    gap.px = 0;
  }
  gap.hit_image_edge = (x < 0 || x >= white_row.cols);
  return gap;
}

// 该图像行上横向 1 像素等于多少厘米。行超出地面标定范围时返回 false。
bool row_cm_per_px(int y, int center_x, double & cm_per_px)
{
  const auto a = image_to_ground(center_x, y);
  const auto b = image_to_ground(center_x + 16, y);
  if (!a || !b) {
    return false;
  }
  const double d = std::abs(a->x - b->x);
  if (d < 1e-6) {
    return false;
  }
  cm_per_px = d / 16.0;
  return true;
}

// ============================================================
// V3f：只保留“与车前方那一点连通”的白路
//
// 现场问题：白路、灰地面、白墙、窗在 HSV 上几乎不可分 ——
// 实测 ROI 内 75~79% 被判成白路（白路 V 中位数 181 / 灰地面 180，S 都≈0）。
// 后果：质心被拉到赛道外（lap2 起 +1.35 rad/s 硬左转）、锥间隙量穿赛道边界
// （同一侧 lap1 39.0 cm / lap2 17.6 cm）、多行通道把墙当路面（nfill=ffill=1.00）。
//
// 蓝地是赛道的物理边界，而墙、地面、赛道外的白岛都不与近处路面连通。
// 用连通性筛，跟亮度、颜色都无关，反光和暗面都不影响。
// ============================================================
void keep_vehicle_component(cv::Mat & mask, int seed_x, int seed_y)
{
  if (mask.empty() || mask.type() != CV_8U || mask.cols <= 0 || mask.rows <= 0) {
    return;
  }
  cv::Mat labels;
  const int label_count = cv::connectedComponents(mask, labels, 8, CV_32S);
  if (label_count <= 1) {
    mask.setTo(0);
    return;
  }
  const int x0 = std::clamp(seed_x, 0, mask.cols - 1);
  const int y0 = std::clamp(seed_y, 0, mask.rows - 1);

  int label = 0;
  if (mask.at<unsigned char>(y0, x0) != 0) {
    label = labels.at<int>(y0, x0);
  } else {
    // 车头正下方可能正好压在蓝地/阴影上：往上、往两侧找最近的白色像素。
    for (int dy = 0; dy <= 40 && label == 0; ++dy) {
      const int y = y0 - dy;
      if (y < 0) {
        break;
      }
      for (int dx = 0; dx <= 48 && label == 0; ++dx) {
        for (int sgn = -1; sgn <= 1 && label == 0; sgn += 2) {
          const int x = x0 + sgn * dx;
          if (x < 0 || x >= mask.cols) {
            continue;
          }
          if (mask.at<unsigned char>(y, x) != 0) {
            label = labels.at<int>(y, x);
            break;
          }
        }
      }
    }
  }

  // ============================================================
  // V3h5（2026-12-01 19:50）：车头贴到蓝垫/黑边时，正下方 ±48 px、向上 40 px
  // 里可能一颗白像素都没有 -> label 保持 0 -> 整幅掩膜被清零 -> 线检测归零
  // -> 丢线 -> 低速爬 1.5 s -> 永久停，而且停下后视角不变、永远恢复不了。
  // 19:03 那轮实测：卡死 20 s，底部只有 x≈590 起（右侧白墙/路沿）有白，
  // 现有种子搜索范围（±48 px）够不到。
  // 这条兜底：沿底部往上找“离车头正前方最近的白像素”，找到就保留它所在的
  // 连通域；一行都没有才继续按原逻辑清零（= 画面里真的没有白）。
  // 只在原来会清零的情况下生效，正常行驶时行为完全不变。
  // ============================================================
  if (label == 0) {
    constexpr int kFallbackRows = 100;
    for (int dy = 0; dy <= kFallbackRows && label == 0; ++dy) {
      const int y = y0 - dy;
      if (y < 0) {
        break;
      }
      int best_x = -1;
      int best_dx = 0;
      for (int x = 0; x < mask.cols; ++x) {
        if (mask.at<unsigned char>(y, x) == 0) {
          continue;
        }
        const int dx = x > x0 ? x - x0 : x0 - x;
        if (best_x < 0 || dx < best_dx) {
          best_x = x;
          best_dx = dx;
        }
      }
      if (best_x >= 0) {
        label = labels.at<int>(y, best_x);
      }
    }
  }

  if (label == 0) {
    mask.setTo(0);
    return;
  }

  cv::Mat keep = cv::Mat::zeros(mask.size(), CV_8U);
  for (int y = 0; y < mask.rows; ++y) {
    const int * label_row = labels.ptr<int>(y);
    unsigned char * keep_row = keep.ptr<unsigned char>(y);
    for (int x = 0; x < mask.cols; ++x) {
      if (label_row[x] == label) {
        keep_row[x] = 255;
      }
    }
  }
  mask = keep;
}

// V3f：white_seed_connected 的运行时开关（在 declare_parameters 里赋值）。
// 放进文件作用域是为了让 const 的 process_image() 也能读到。
bool g_white_seed_connected = true;
// V3h9：黄线桥接白路连通域 + 黄线近区底部占比门槛（避免起点远距提前触发）。
bool g_yellow_bridge_white_mask = true;
double g_yellow_min_bottom_ratio = 0.72;
// V3h13：反弯提前释放 lane_bias（避免 2.5s 拖尾在环岛入弯后抵消回正转向）。
bool g_v3h13_lane_bias_curve_release = true;
// V3h14：红色禁停区合并整块包围盒并在更近时优先于远处红锥。
bool g_v3h14_red_zone_priority = true;
// V3h15：白路前视掩膜直接扣除外扩红锥与红禁停区，选最宽自由白道（专治环岛出口撞锥）。
bool g_v3h15_mask_red_in_white = true;
double g_v3h15_cone_pad_px = 24.0;
double g_v3h15_cone_min_bottom = 0.34;
double g_v3h16_cone_max_bottom = 0.62;
double g_v3h15_rz_pad_px = 44.0;
bool g_v3h16_keep_ref_selection = true;
bool g_v3h16_lane_bias_far_release = true;
bool g_v3h16_no_stack_inside_bias = true;
// V4-Final：急弯远瞻提前打舵 + 红区车尾滞留状态
bool g_v4_far_blend_enable = true;
double g_v4_far_blend_thresh = 0.23;
double g_v4_far_blend_weight = 0.72;
double g_v4_last_rl_tick = -1e9;
bool g_v4_last_rl_on_left = true;
// V4.6-Lite：环岛近锥防死区 + 可选盲区防急回舵运行时状态
double g_v46_last_close_cone_tick = -1e9;
int g_v46_last_close_cone_side = 0;
double g_v46_blind_dist_m = 0.0;
double g_v46_last_step_tick = -1e9;
// V4.11-ZeroCone：低门槛黄线预刹与贴边自动切断 lane_bias（供 const process_image 读取）
double g_v48_yellow_preslow_ratio = 0.005;
bool g_v48_lane_bias_edge_cut = true;
// V5.0-Apex：Bonus 数字视觉制导保持（供 const process_image 读取）
bool g_v5_bonus_commit_enable = true;
double g_v5_bonus_edge_cut_cm = 9.5;
double g_v53_bonus_edge_raw_err_min = 0.24;
// V4.12-Final：环岛累计转角跟踪 + 蓝V双分支出口锁定 + 可选转向平滑限速状态
struct RoundaboutYaw
{
  void observe(double odom_yaw, double dt)
  {
    if (!previous_valid) {
      previous_yaw = odom_yaw;
      previous_valid = true;
      return;
    }

    constexpr double rad_to_deg = 57.29577951308232;
    const double delta = odom_yaw - previous_yaw;
    previous_yaw = odom_yaw;
    const double delta_deg = std::atan2(std::sin(delta), std::cos(delta)) * rad_to_deg;
    if (std::abs(delta_deg) < 0.15) {
      straight_s += dt;
      if (straight_s >= 1.2) {
        turn_deg = 0.0;
        opposite_deg = 0.0;
        opposite_samples = 0;
      }
      return;
    }

    straight_s = 0.0;
    if (turn_deg * delta_deg < 0.0) {
      opposite_deg += delta_deg;
      ++opposite_samples;
      // 反向转弯确认后，从这段新弧开始积累，保留确认前的新方向转角。
      if (opposite_samples >= 3 && std::abs(opposite_deg) >= 12.0) {
        turn_deg = opposite_deg;
        opposite_deg = 0.0;
        opposite_samples = 0;
      }
      return;
    }

    turn_deg = std::clamp(turn_deg + opposite_deg + delta_deg, -360.0, 360.0);
    opposite_deg = 0.0;
    opposite_samples = 0;
  }

  double exit_angle() const
  {
    // 明显反转还在确认时，旧弧的方向不适合用来选出口。
    return std::abs(opposite_deg) >= 4.0 ? 0.0 : turn_deg + opposite_deg;
  }

  double previous_yaw = 0.0;
  bool previous_valid = false;
  double turn_deg = 0.0;
  double opposite_deg = 0.0;
  int opposite_samples = 0;
  double straight_s = 0.0;
};
RoundaboutYaw g_v412_rb_yaw;
double g_v412_exit_until = -1e9;
double g_v412_exit_sign = 0.0;
double g_v412_exit_cooldown_until = -1e9;
double g_v412_prev_yaw = 0.0;

struct CurveConePass {
  int side = 0;
  int candidate = 0;
  int votes = 0;
  double seen = -100.0;
  bool blocked = false;
  // V3d：blocked 从哪一刻开始，用来做超时解锁（停住后画面冻结，判据不会自己变好）。
  double blocked_at = -1.0;
  std::optional<cv::Point2d> cone_odom;
  double cone_stamp = -100.0;
  double last_path_yaw = 0.0;
  double rejoin_started = -1.0;
  // V3d：环 2/3 的“锥底单行自由宽度 + 锥底地面坐标”，把第一环岛那套接管转向搬过来。
  double left_cm = -1.0;
  double right_cm = -1.0;
  double gap_tick = -1000.0;
  std::optional<cv::Point2d> cone_base;
};
CurveConePass curve_pass_default;
CurveConePass first_checked_pass;
struct FirstConePreview {
  int candidate = 0;
  int votes = 0;
  double seen = -100.0;
};
FirstConePreview first_cone_preview;
struct FirstRoundaboutConePass {
  int side = 0;
  int candidate = 0;
  int votes = 0;
  double seen = -1.0;
  double blocked_since = -1.0;
  double trusted_yaw = 0.0;
  bool stopped = false;
  // V3b：最近一次有效测量的两侧自由宽度（厘米）与锥底地面位置。
  double left_cm = -1.0;
  double right_cm = -1.0;
  double gap_tick = -1000.0;
  std::optional<cv::Point2d> cone_base;
  // V3b：停车恢复（后退一段再重新评估），停车不再是终态。
  double stopped_at = -1.0;
  double backup_until = -1.0;
  int recoveries = 0;
};
FirstRoundaboutConePass first_roundabout_pass;

CornerTurnRuntime g_corner;

// 红锥贴脸时的避让方向锁定（跨帧，不能放进每帧重置的 g_red_avoid）。
double g_red_side_hold = 0.0;
double g_red_side_hold_until = 0.0;

}  // namespace

namespace line_follower
{

LineFollowerNode::LineFollowerNode()
: Node("line_follower_node")
{
  declare_parameters();
  setup_interfaces();

  const int kernel_size = std::max<int>(1, morph_kernel_);
  morph_element_ = cv::getStructuringElement(
    cv::MORPH_RECT, cv::Size(kernel_size, kernel_size));
  last_detection_time_ = this->now();
  yellow_line_detection_time_ = this->now();
  last_state_ = TrackState::LOST;
  yellow_line_stop_active_ = false;
  yellow_line_detection_count_ = 0;
  yellow_line_latched_ = false;
  yellow_clear_frames_ = 0;
  permanent_stop_ = false;
  start_enabled_ = false;
  red_left_votes_ = 0;
  red_right_votes_ = 0;
  red_turning_ = false;
  red_turn_end_time_ = this->now();
  last_red_overlay_valid_ = false;

  RCLCPP_INFO(
    this->get_logger(),
    "Line follower subscribing to '%s', publishing cmd_vel on '%s', start_topic: '%s'",
    image_topic_.c_str(), cmd_vel_topic_.c_str(), start_topic_.c_str());
}

void LineFollowerNode::declare_parameters()
{
  this->declare_parameter("image_topic", "/ascamera/camera_publisher/rgb/image0");
  this->declare_parameter("cmd_vel_topic", "/cmd_vel");
  this->declare_parameter("debug_image_topic", "line_follower/debug_image");
  this->declare_parameter("line_state_topic", "line_follower/track_state");
  this->declare_parameter("start_topic", "line_follower/start_cmd");
  this->declare_parameter("stop_cmd_topic", "/cmd_vel_stop");
  this->declare_parameter("line_centroid_topic", "line_follower/centroid");
  // 岔道目标偏置话题与超时：超过 timeout 没收到新偏置就自动归零，
  // 避免某一帧的决策一直粘在车上。
  this->declare_parameter("lane_bias_topic", "line_follower/lane_bias");
  this->declare_parameter("lane_bias_timeout", 1.5);
  // 弯道内侧偏置：误差超过阈值时把目标点往弯内挪这么多（归一化）。
  this->declare_parameter("curve_inside_bias", 0.10);
  this->declare_parameter("curve_inside_error_min", 0.12);
  // V3h2：出弯回正阻尼（治直角弯出弯切外线）。
  // 注意：这些参数必须在 declare_parameters 里声明，只在 get_parameter 里读会抛异常。
  this->declare_parameter("exit_straighten_enable", true);
  this->declare_parameter("exit_straighten_max_error", 0.25);
  this->declare_parameter("exit_straighten_min_rate", 0.25);
  this->declare_parameter("exit_straighten_gain", 0.8);
  this->declare_parameter("exit_straighten_arm_error", 0.40);
  this->declare_parameter("exit_straighten_arm_seconds", 0.80);
  // V3h8：出弯回正门控（远带已不再同向弯曲 + 未处于数字岔道 lane_bias）。
  this->declare_parameter("exit_straighten_far_gate_enable", true);
  this->declare_parameter("exit_straighten_far_same_max", 0.08);
  this->declare_parameter("exit_straighten_block_lane_bias", true);
  // V3h2e：两个原本写死的速度，改成可调参数（默认值 = 原值，行为不变）。
  this->declare_parameter("ring23_corridor_speed", 0.12);
  this->declare_parameter("cone_lap1_speed_floor", 0.15);
  // V3h3：掩膜不可信时不再追质心（近带白占比过低 -> 保持航向）。
  this->declare_parameter("error_gate_enable", true);
  this->declare_parameter("error_gate_near_fill", 0.62);
  // V3h4（P0）：环 2/3 走廊判据不通过时的“慢爬出口”，代替硬停。
  this->declare_parameter("ring23_creep_enable", true);
  this->declare_parameter("ring23_creep_speed", 0.06);
  this->declare_parameter("ring23_creep_seconds", 1.5);

  this->declare_parameter("target_speed", 0.6);
  this->declare_parameter("max_speed", 1.0);
  this->declare_parameter("min_speed", 0.0);
  this->declare_parameter("max_yaw_rate", 1.2);
  this->declare_parameter("kp", 1.8);

  this->declare_parameter("roi_top_ratio", 0.5);
  this->declare_parameter("roi_bottom_ratio", 0.05);
  this->declare_parameter("gaussian_kernel", 5);
  this->declare_parameter("binary_threshold", 160.0);
  this->declare_parameter("morph_kernel", 5);
  this->declare_parameter("morph_iterations", 2);
  this->declare_parameter("min_contour_area", 2000.0);
  this->declare_parameter("invert_binary", false);
  this->declare_parameter("use_white_filter", false);
  this->declare_parameter("white_h_low", 0);
  this->declare_parameter("white_h_high", 180);
  this->declare_parameter("white_s_max", 60);
  this->declare_parameter("white_v_min", 180);

  this->declare_parameter("use_yellow_filter", false);
  this->declare_parameter("yellow_h_low", 20);
  this->declare_parameter("yellow_h_high", 40);
  this->declare_parameter("yellow_s_min", 80);
  this->declare_parameter("yellow_v_min", 120);
  this->declare_parameter("yellow_area_ratio_threshold", 0.1);
  this->declare_parameter("yellow_stop_duration", 1.0);
  this->declare_parameter("yellow_permanent_count", 5);
  this->declare_parameter("yellow_clear_frames", 10);
  this->declare_parameter("enable_intersection_probe", false);
  this->declare_parameter("intersection_band_height", 50);
  this->declare_parameter("intersection_dark_ratio_threshold", 0.9);
  this->declare_parameter("intersection_turn_speed", 0.2);
  this->declare_parameter("intersection_turn_yaw_rate", 0.8);
  this->declare_parameter("intersection_turn_duration", 1.0);
  this->declare_parameter("intersection_cooldown", 2.0);
  // 红色避障
  this->declare_parameter("enable_red_filter", false);
  this->declare_parameter("red_h_low_1", 0);
  this->declare_parameter("red_h_high_1", 10);
  this->declare_parameter("red_h_low_2", 160);
  this->declare_parameter("red_h_high_2", 180);
  this->declare_parameter("red_s_min", 100);
  this->declare_parameter("red_v_min", 80);
  this->declare_parameter("red_area_ratio_threshold", 0.005);
  this->declare_parameter("red_turn_yaw", 0.6);
  this->declare_parameter("red_turn_linear", 0.0);
  this->declare_parameter("red_turn_duration", 1.0);
  this->declare_parameter("red_vote_frames", 8);
  this->declare_parameter("red_divider_angle_deg", 0.0);

  // 连续弯辅助：默认关闭，关闭时完全沿用原 70% near + 30% far 逻辑。
  this->declare_parameter("enable_continuous_curve_assist", false);
  this->declare_parameter("reverse_curve_min_error", 0.12);
  this->declare_parameter("reverse_curve_threshold", 0.35);
  this->declare_parameter("reverse_curve_confirm_frames", 3);
  this->declare_parameter("reverse_curve_clear_frames", 4);
  this->declare_parameter("reverse_curve_speed", 0.16);
  this->declare_parameter("sharp_curve_threshold", 0.50);
  this->declare_parameter("sharp_curve_speed", 0.20);

  // 柔性红锥避让：默认关闭，关闭时保留原固定时间 red_turning_ 控制。
  this->declare_parameter("enable_soft_red_avoidance", false);
  this->declare_parameter("red_soft_yaw", 0.30);
  // 1129：锥底间隙锁定绕行侧后，合成角速度必须朝该侧的最小幅值。
  this->declare_parameter("first_roundabout_ground_guard", false);
  this->declare_parameter("second_roundabout_metric_preview", false);
  this->declare_parameter("cone_lock_steer_enable", false);
  this->declare_parameter("cone_lock_min_yaw", 0.40);
  // 1129c：第二环岛也用第一环岛同款「锥底单行白宽」选侧 + 方向硬约束。
  // 红锥方向锁定（默认关闭，保持与原版一致的基线行为）。
  this->declare_parameter("red_center_escape_enable", false);
  // +1 固定向左避，-1 固定向右避，0 = 跟着巡线转弯方向（弯内）
  this->declare_parameter("red_center_escape", 0.0);
  this->declare_parameter("red_near_ratio", 0.35);
  // 红色目标非常靠近时，即使道路走廊判断有偏差，也强制允许避让。
  this->declare_parameter("red_very_close_ratio", 0.72);
  this->declare_parameter("red_corridor_half_width_ratio", 0.42);
  this->declare_parameter("red_soft_speed", 0.15);
  this->declare_parameter("red_soft_curve_yaw_limit", 0.15);

  // 红色目标分类与连续弯防碰撞参数。
  // 横向红线：宽高比很大且横跨画面较宽时，不作为红锥进入 soft avoidance。
  this->declare_parameter("red_line_aspect_ratio_min", 3.0);
  this->declare_parameter("red_line_min_width_ratio", 0.30);

  // 小红锥按“单个有效轮廓面积 / ROI 面积”判断，不能再把所有红色噪点面积相加。
  this->declare_parameter("red_cone_area_ratio_threshold", 0.0006);
  this->declare_parameter("red_cone_min_bbox_width", 4);
  this->declare_parameter("red_cone_min_bbox_height", 4);

  // 动态斥力：risk=0 时为 red_soft_yaw，risk=1 时放大到
  // red_soft_yaw * (1 + red_repulsion_gain)。
  this->declare_parameter("red_repulsion_gain", 1.5);

  // 当巡线正在朝红锥一侧转时，最多削弱到该比例，不能把弯道转向完全清零。
  this->declare_parameter("red_lane_keep_min_factor", 0.40);

  // 红色避障只允许减速，不允许停车。无论红线还是红锥，最低保持该前进速度。
  this->declare_parameter("red_min_forward_speed", 0.06);

  // 红色停车线也需要绕行。若左右可用空间近似相同，使用该固定避让方向：
  // -1 = 向右绕，+1 = 向左绕。
  this->declare_parameter("red_line_fallback_direction", -1);
  this->declare_parameter("red_line_soft_yaw", 0.35);
  this->declare_parameter("red_line_speed", 0.12);

  // 丢线不停车：超过 line_lost_stop_time 只切换 LOST 状态，仍低速前进。
  this->declare_parameter("line_lost_stop_time", 0.8);
  this->declare_parameter("line_lost_forward_speed", 0.06);
  this->declare_parameter("line_lost_yaw_hold_factor", 0.85);
  this->declare_parameter("speed_gain_damping", 0.5);
  this->declare_parameter("publish_debug_image", true);

  // ============================================================
  // 路尽头右拐（岔道直道 → 右拐）
  // ============================================================
  // 打开后，只要检测到“近带+远带都满宽(全白)、同时前方顶部已经没有白路”
  // 就认定路到头，接管为强制右拐，直到重新捕获有边界的白路。
  this->declare_parameter("enable_road_end_right_turn", true);

  // -1 = 向右拐，+1 = 向左拐（角度正方向是逆时针/左）。
  this->declare_parameter("road_end_turn_sign", -1.0);

  // 满宽判定：窄路巡线时 fill 明显小于 1（有蓝地/黑胶带边界）。
  this->declare_parameter("road_end_full_fill", 0.97);
  this->declare_parameter("road_end_top_white_max", 0.15);
  this->declare_parameter("road_end_trigger_frames", 2);
  // 预测式触发：全白直道上顶部白色占比突然掉这么多，就认为前方开始到头。
  this->declare_parameter("road_end_top_drop", 0.10);

  // 拐之前先减速，给识别和转向留时间。
  // 默认关闭(0)：直道上 near 带本来就满宽，阈值给大了会整条直道压速；
  // 而且拐弯点由画面位置决定，提前减速并不增加余量，留给现场按需调。
  this->declare_parameter("road_end_pre_slow_top_white", 0.0);
  this->declare_parameter("road_end_pre_slow_speed", 0.18);

  // 接管后的转向指令。
  this->declare_parameter("road_end_turn_yaw", 1.20);
  this->declare_parameter("road_end_turn_speed", 0.14);
  this->declare_parameter("road_end_turn_max_seconds", 2.5);

  // 重新捕获白路：近带有边界（不是满宽）且横向误差足够小。
  this->declare_parameter("road_end_reacquire_error", 0.65);
  this->declare_parameter("road_end_reacquire_width", 0.85);
  this->declare_parameter("road_end_reacquire_frames", 3);

  // 收口方式：按里程计航向变化量结束拐弯。
  // 现场日志：只看视觉重新捕获时，COMMIT 每次都跑满 2.5 s（≈172°），
  // 车在路口原地转过去，压线、撞锥都是这个原因。
  this->declare_parameter("road_end_turn_degrees", 85.0);
  this->declare_parameter("road_end_turn_seconds", 1.2);   // 没有里程计时的退路
  // 里程计存在但角度明显偏小时，按这个时间强制收口（不要再死等到 2.5 s）。
  this->declare_parameter("road_end_turn_seconds_max", 1.6);
  this->declare_parameter("road_end_odom_topic", "/odom");
  // 更严格的视觉早退条件：确实看到窄路了才提前结束，避免宽路误判。
  this->declare_parameter("road_end_reacquire_strict_width", 0.60);
  this->declare_parameter("road_end_reacquire_strict_error", 0.35);

  // 拐完还没找到路：原地向右搜路的时间；搜不到就停车。
  this->declare_parameter("road_end_search_yaw", 1.00);
  this->declare_parameter("road_end_search_seconds", 1.5);

  // 触发后冷却时间，避免同一个弯反复触发。
  this->declare_parameter("road_end_cooldown", 2.0);

  // ============================================================
  // V3b：第一环岛锥底单行自由宽度选侧
  // ============================================================
  // 通过所需的单侧自由宽度（厘米）。车宽 19 cm，两侧各留 1.5 cm 余量。
  this->declare_parameter("cone_gap_needed_cm", 22.0);
  // 两侧都能过时，宽度差达到该值才换侧，避免左右抖动。
  this->declare_parameter("cone_gap_diff_cm", 3.0);
  // 因锥边界锁停后的恢复：后退一小段再重新选侧。
  this->declare_parameter("cone_backup_enable", true);
  this->declare_parameter("cone_backup_speed", -0.06);
  this->declare_parameter("cone_backup_seconds", 1.8);
  this->declare_parameter("cone_backup_max", 2);

  // ============================================================
  // V3d：环 2/3（黄线 2 之后）的三处修复
  // ============================================================
  // 1) 锁定侧一旦失效就允许换侧，不再要求 bottom<0.55。
  this->declare_parameter("cone_reselect_any_bottom", true);
  // 2) blocked 超时解锁：停住后画面冻结，判据不会自己变好。
  this->declare_parameter("cone_blocked_timeout", 1.0);
  // 3) 侧别接管转向：环 2/3 也做“自由间隙中点”纯追踪。
  this->declare_parameter("ring23_pursuit_enable", true);
  this->declare_parameter("ring23_pursuit_speed", 0.20);
  this->declare_parameter("ring23_pursuit_kappa_max", 2.0);
  // 4) 路尽头预测式触发收紧：原来 top_drop 1 帧就拐，宽白区会误触发。
  this->declare_parameter("road_end_top_drop_frames", 2);
  this->declare_parameter("road_end_top_white_confirm", 0.35);

  // V3e：环 2/3 用“锁定侧单行自由宽度”放行，不再让 88%×23 cm 多行通道一票否决。
  this->declare_parameter("ring23_gap_gate_enable", true);

  // ============================================================
  // V3f：白路连通域 + 丢线超时停车
  // ============================================================
  // 只保留与车前方连通的白路。关掉即退回 V3e 的行为（用于对照）。
  this->declare_parameter("white_seed_connected", true);
  // 丢线后低速爬行多少秒就停车；0 = 关闭（恢复“一直低速前进”）。
  this->declare_parameter("line_lost_stop_after", 1.5);
  g_white_seed_connected = this->get_parameter("white_seed_connected").as_bool();

  // V3g：路尽头自动右拐只在黄线计数达到该值（默认 2）之后才允许。
  // 设 1 = 等同关闭这个限制（退回 V3f 行为）。
  this->declare_parameter("road_end_min_yellow_count", 2);
  // V3h：上界。默认 2 = 只在“黄线 2 之后、黄线 3 之前”这段允许，
  // 第二环岛（黄线 3 之后）不再误触发。
  this->declare_parameter("road_end_max_yellow_count", 2);
  // V3h：纯追踪只在“锥确实在路上”时接管转向。
  // 17:20 那轮锥已经在车左前方 26~40 cm（根本不在路径上），追踪还在按
  // “间隙中点”给目标，算出的 target_x 是 −36.8，纯属噪声。
  this->declare_parameter("ring23_pursuit_max_offset_cm", 25.0);
  // 间隙窄于该值就认为这一侧过不去，不接管转向。
  this->declare_parameter("ring23_pursuit_min_gap_cm", 10.0);
  // V3h6/V3h7/V3h9：锁锥清岔道偏置、环 1 锁锥保持时长、黄线桥接白路、黄线近区门控、
  // 环 2/3 慢爬净空侧打舵与纯追踪侧向限幅/释放。
  this->declare_parameter("v3h6_clear_lane_bias_on_cone_lock", true);
  this->declare_parameter("v3h7_cone_hold_sec", 1.5);
  this->declare_parameter("yellow_bridge_white_mask", true);
  this->declare_parameter("yellow_min_bottom_ratio", 0.72);
  this->declare_parameter("ring23_creep_side_yaw", 0.30);
  this->declare_parameter("ring23_pursuit_max_y_cm", 72.0);
  this->declare_parameter("ring23_pursuit_clear_x_cm", 15.0);
  this->declare_parameter("ring23_pursuit_max_cone_offset_cm", 19.0);
  // V3h12：环 1 cone-lock 几何门控（避免白路中心已在绕行侧时仍强行反打进蓝岛）。
  this->declare_parameter("cone_lock_min_bottom", 0.30);
  this->declare_parameter("cone_lock_smart_gate", true);
  // V3h13：反弯提前释放 lane_bias + 环 2/3 慢爬防外推蓝布门控。
  this->declare_parameter("v3h13_lane_bias_curve_release", true);
  this->declare_parameter("v3h13_creep_boundary_guard", true);
  this->declare_parameter("v3h13_creep_guard_near_err", 0.38);
  this->declare_parameter("v3h13_creep_guard_road_mult", 0.40);
  // V3h14-B：红色禁停区大幅避让 + 环 1 出弯贴脸红锥渐进强避。
  this->declare_parameter("v3h14_red_zone_priority", true);
  this->declare_parameter("v3h14_red_zone_margin_px", 55.0);
  this->declare_parameter("v3h14_red_zone_push_yaw", 0.85);
  this->declare_parameter("v3h14_close_cone_bottom", 0.44);
  this->declare_parameter("v3h14_close_cone_yaw", 0.90);
  // V3h15 + V3h16：温和中距扣锥（0.34..0.62防贴脸推上蓝边）+ 保持近距选道 + 远带反弯即释 lane_bias + 禁止贴脸换侧。
  this->declare_parameter("v3h15_mask_red_in_white", true);
  this->declare_parameter("v3h15_cone_pad_px", 24.0);
  this->declare_parameter("v3h15_cone_min_bottom", 0.34);
  this->declare_parameter("v3h16_cone_max_bottom", 0.62);
  this->declare_parameter("v3h15_creep_road_mult", 0.75);
  this->declare_parameter("v3h15_unified_cone_guard", true);
  this->declare_parameter("v3h16_keep_ref_selection", true);
  this->declare_parameter("v3h16_lane_bias_far_release", true);
  this->declare_parameter("v3h16_no_stack_inside_bias", true);
  this->declare_parameter("v3h16_reselect_max_bottom", 0.65);
  // V4-Final：0碰锥+0红区+压黑线优化（全部可由 YAML 独立开关控制）
  this->declare_parameter("v4_far_blend_enable", true);
  this->declare_parameter("v4_far_blend_thresh", 0.23);
  this->declare_parameter("v4_far_blend_weight", 0.72);
  this->declare_parameter("v4_hairpin_speed", 0.09);
  this->declare_parameter("v4_pursuit_mid_enable", true);
  this->declare_parameter("v4_pursuit_require_cone", true);
  this->declare_parameter("v4_pursuit_gap_frac", 0.52);
  this->declare_parameter("v4_pursuit_outer_margin_cm", 10.2);
  this->declare_parameter("v4_pursuit_min_cone_off_cm", 17.5);
  this->declare_parameter("v4_pursuit_hard_clear_x_cm", 20.0);
  this->declare_parameter("v4_pursuit_near_err_guard", 0.26);
  this->declare_parameter("v4_pursuit_y_lead_cm", 16.0);
  this->declare_parameter("v4_pursuit_safe_merge", true);
  this->declare_parameter("v4_gap_override_wrong_side", true);
  this->declare_parameter("v4_gap_override_need_cm", 22.0);
  this->declare_parameter("v4_gap_override_bad_cm", 14.0);
  this->declare_parameter("v4_edge_guard_enable", true);
  this->declare_parameter("v4_edge_guard_margin_cm", 15.5);
  this->declare_parameter("v4_edge_guard_gain", 0.28);
  this->declare_parameter("v4_edge_guard_max_yaw", 1.05);
  this->declare_parameter("v4_rl_edge_safe_enable", true);
  this->declare_parameter("v4_rl_edge_safe_cm", 10.2);
  this->declare_parameter("v4_red_line_rear_hold_sec", 0.90);
  this->declare_parameter("v4_red_line_rear_back_yaw", 0.05);
  this->declare_parameter("v4_no_phantom_creep", true);
  // V4.6-Lite：环岛近锥防死区底舵（默认 0.50，外侧黑线 10.5~13.5 cm 软限幅）+ 盲区防急回舵（默认 0.0 关，可现场一键开启）
  this->declare_parameter("v46_headon_escape_yaw", 0.50);
  this->declare_parameter("v46_blind_hold_m", 0.0);
  this->declare_parameter("v46_blind_arm_max_lat_cm", 15.5);
  this->declare_parameter("v46_blind_arm_min_br", 0.70);
  this->declare_parameter("v46_blind_oob_edge_cm", 13.5);
  this->declare_parameter("v46_blind_oob_ne", 0.36);
  this->declare_parameter("v46_blind_oob_back_yaw", 1.50);
  // V4.11-ZeroCone：黄线预刹 + 贴边切断 lane_bias + 曲率恒定速度自适应 kp + 居中环岛提速 + 见锥零妥协
  this->declare_parameter("v47_yellow_preslow_speed", 0.15);
  this->declare_parameter("v48_yellow_preslow_ratio", 0.005);
  this->declare_parameter("v48_lane_bias_edge_cut", true);
  this->declare_parameter("v48_kp_speed_ref", 0.0);
  this->declare_parameter("v48_kp_speed_max_mult", 1.70);
  this->declare_parameter("v47_safe_hairpin_speed", 0.15);
  this->declare_parameter("v411_cone_tight_hairpin", true);
  this->declare_parameter("v47_far_corridor_speed", 0.16);
  // V4.12-Final：在路红锥过滤（过滤3米外/蓝垫外锥）+ 360度环岛蓝V双分支出口锁定 + 可选转向平滑限速
  this->declare_parameter("v412_yaw_slew_rate", 0.0);
  this->declare_parameter("v412_cone_guard_min_bottom", 0.28);
  this->declare_parameter("v412_cone_guard_min_adj_white", 400);
  this->declare_parameter("v412_rb_exit_enable", true);
  this->declare_parameter("v412_rb_exit_min_yaw_deg", 85.0);
  this->declare_parameter("v412_rb_exit_yaw", 0.65);
  this->declare_parameter("v412_rb_exit_speed", 0.18);
  this->declare_parameter("v412_rb_exit_sec", 0.40);
  // V5.0-Apex：顶带远瞻入弯预减速 + Bonus 视觉制导全覆盖保持 + 贴边/红区/黄线可配极速
  this->declare_parameter("v47_top_entry_preslow_speed", 0.34);
  this->declare_parameter("v5_bonus_commit_enable", true);
  this->declare_parameter("v5_bonus_edge_cut_cm", 9.5);
  this->declare_parameter("v5_bonus_edge_guard_cm", 10.2);
  this->declare_parameter("v5_bonus_homing_speed", 0.34);
  this->declare_parameter("v5_edge_guard_slow_speed", 0.17);
  this->declare_parameter("v5_rl_hold_speed", 0.14);
  this->declare_parameter("v5_yellow_preslow_min_bottom", 0.16);
  // V5.2-SafeCalm：红区对侧黑线软护边 + 红区后已压界立即放行回救（治 164841 冲右蓝岛）
  this->declare_parameter("v52_rl_opp_guard_enable", true);
  this->declare_parameter("v53_bonus_edge_raw_err_min", 0.24);
  g_v5_bonus_commit_enable =
    this->get_parameter("v5_bonus_commit_enable").as_bool();
  g_v5_bonus_edge_cut_cm = clamp(
    this->get_parameter("v5_bonus_edge_cut_cm").as_double(), 5.0, 20.0);
  g_v53_bonus_edge_raw_err_min = clamp(
    this->get_parameter("v53_bonus_edge_raw_err_min").as_double(), 0.0, 0.60);
  g_v48_yellow_preslow_ratio = clamp(
    this->get_parameter("v48_yellow_preslow_ratio").as_double(), 0.001, 0.05);
  g_v48_lane_bias_edge_cut =
    this->get_parameter("v48_lane_bias_edge_cut").as_bool();
  g_v4_far_blend_enable = this->get_parameter("v4_far_blend_enable").as_bool();
  g_v4_far_blend_thresh = clamp(
    this->get_parameter("v4_far_blend_thresh").as_double(), 0.10, 0.80);
  g_v4_far_blend_weight = clamp(
    this->get_parameter("v4_far_blend_weight").as_double(), 0.30, 0.85);
  g_yellow_bridge_white_mask = this->get_parameter("yellow_bridge_white_mask").as_bool();
  g_yellow_min_bottom_ratio = clamp(
    this->get_parameter("yellow_min_bottom_ratio").as_double(), 0.0, 0.95);
  g_v3h13_lane_bias_curve_release =
    this->get_parameter("v3h13_lane_bias_curve_release").as_bool();
  g_v3h14_red_zone_priority =
    this->get_parameter("v3h14_red_zone_priority").as_bool();
  g_v3h15_mask_red_in_white =
    this->get_parameter("v3h15_mask_red_in_white").as_bool();
  g_v3h15_cone_pad_px = clamp(
    this->get_parameter("v3h15_cone_pad_px").as_double(), 0.0, 120.0);
  g_v3h15_cone_min_bottom = clamp(
    this->get_parameter("v3h15_cone_min_bottom").as_double(), 0.15, 0.70);
  g_v3h16_cone_max_bottom = clamp(
    this->get_parameter("v3h16_cone_max_bottom").as_double(), 0.30, 1.05);
  g_v3h15_rz_pad_px = clamp(
    this->get_parameter("v3h14_red_zone_margin_px").as_double(), 0.0, 120.0);
  g_v3h16_keep_ref_selection =
    this->get_parameter("v3h16_keep_ref_selection").as_bool();
  g_v3h16_lane_bias_far_release =
    this->get_parameter("v3h16_lane_bias_far_release").as_bool();
  g_v3h16_no_stack_inside_bias =
    this->get_parameter("v3h16_no_stack_inside_bias").as_bool();

  image_topic_ = this->get_parameter("image_topic").as_string();
  cmd_vel_topic_ = this->get_parameter("cmd_vel_topic").as_string();
  debug_image_topic_ = this->get_parameter("debug_image_topic").as_string();
  line_state_topic_ = this->get_parameter("line_state_topic").as_string();
  start_topic_ = this->get_parameter("start_topic").as_string();
  stop_cmd_topic_ = this->get_parameter("stop_cmd_topic").as_string();
  line_centroid_topic_ = this->get_parameter("line_centroid_topic").as_string();

  target_speed_ = this->get_parameter("target_speed").as_double();
  max_speed_ = this->get_parameter("max_speed").as_double();
  min_speed_ = this->get_parameter("min_speed").as_double();
  max_yaw_rate_ = this->get_parameter("max_yaw_rate").as_double();
  kp_ = this->get_parameter("kp").as_double();

  roi_top_ratio_ = this->get_parameter("roi_top_ratio").as_double();
  roi_bottom_ratio_ = this->get_parameter("roi_bottom_ratio").as_double();

  gaussian_kernel_ = this->get_parameter("gaussian_kernel").as_int();
  if (gaussian_kernel_ <= 0) {
    gaussian_kernel_ = 1;
  }
  if (gaussian_kernel_ % 2 == 0) {
    ++gaussian_kernel_;
  }

  binary_threshold_ = this->get_parameter("binary_threshold").as_double();
  morph_kernel_ =
    std::max<int>(1, static_cast<int>(this->get_parameter("morph_kernel").as_int()));
  morph_iterations_ =
    std::max<int>(1, static_cast<int>(this->get_parameter("morph_iterations").as_int()));
  min_contour_area_ = this->get_parameter("min_contour_area").as_double();

  invert_binary_ = this->get_parameter("invert_binary").as_bool();
  use_white_filter_ = this->get_parameter("use_white_filter").as_bool();
  white_h_low_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_h_low").as_int()), 0, 180);
  white_h_high_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_h_high").as_int()), 0, 180);
  if (white_h_low_ > white_h_high_) {
    std::swap(white_h_low_, white_h_high_);
  }
  white_s_max_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_s_max").as_int()), 0, 255);
  white_v_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_v_min").as_int()), 0, 255);

  use_yellow_filter_ = this->get_parameter("use_yellow_filter").as_bool();
  yellow_h_low_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_h_low").as_int()), 0, 180);
  yellow_h_high_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_h_high").as_int()), 0, 180);
  if (yellow_h_low_ > yellow_h_high_) {
    std::swap(yellow_h_low_, yellow_h_high_);
  }
  yellow_s_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_s_min").as_int()), 0, 255);
  yellow_v_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_v_min").as_int()), 0, 255);
  yellow_area_ratio_threshold_ = this->get_parameter("yellow_area_ratio_threshold").as_double();
  yellow_stop_duration_ = this->get_parameter("yellow_stop_duration").as_double();
  yellow_permanent_count_ = std::max<int>(
    1, static_cast<int>(this->get_parameter("yellow_permanent_count").as_int()));
  yellow_clear_frames_required_ = std::max<int>(
    1, static_cast<int>(this->get_parameter("yellow_clear_frames").as_int()));
  enable_intersection_probe_ = this->get_parameter("enable_intersection_probe").as_bool();
  intersection_band_height_ = std::max<int>(
    1, static_cast<int>(this->get_parameter("intersection_band_height").as_int()));
  intersection_dark_ratio_threshold_ =
    this->get_parameter("intersection_dark_ratio_threshold").as_double();
  intersection_turn_speed_ = this->get_parameter("intersection_turn_speed").as_double();
  intersection_turn_yaw_rate_ = this->get_parameter("intersection_turn_yaw_rate").as_double();
  intersection_turn_duration_ = this->get_parameter("intersection_turn_duration").as_double();
  intersection_cooldown_ = this->get_parameter("intersection_cooldown").as_double();
  enable_red_filter_ = this->get_parameter("enable_red_filter").as_bool();
  red_h_low_1_ = this->get_parameter("red_h_low_1").as_int();
  red_h_high_1_ = this->get_parameter("red_h_high_1").as_int();
  red_h_low_2_ = this->get_parameter("red_h_low_2").as_int();
  red_h_high_2_ = this->get_parameter("red_h_high_2").as_int();
  red_s_min_ = this->get_parameter("red_s_min").as_int();
  red_v_min_ = this->get_parameter("red_v_min").as_int();
  red_area_ratio_threshold_ = this->get_parameter("red_area_ratio_threshold").as_double();
  red_turn_yaw_ = this->get_parameter("red_turn_yaw").as_double();
  red_turn_linear_ = this->get_parameter("red_turn_linear").as_double();
  red_turn_duration_ = this->get_parameter("red_turn_duration").as_double();
  red_vote_frames_ = std::max<int>(1, this->get_parameter("red_vote_frames").as_int());
  red_center_escape_enable_ =
    this->get_parameter("red_center_escape_enable").as_bool();
  red_divider_angle_deg_ = this->get_parameter("red_divider_angle_deg").as_double();
  red_divider_angle_rad_ = red_divider_angle_deg_ * (M_PI / 180.0);

  line_lost_stop_time_ = this->get_parameter("line_lost_stop_time").as_double();
  speed_gain_damping_ = this->get_parameter("speed_gain_damping").as_double();
  publish_debug_image_ = this->get_parameter("publish_debug_image").as_bool();
  lane_bias_timeout_ = std::max(0.2, this->get_parameter("lane_bias_timeout").as_double());
  curve_inside_bias_ = clamp(this->get_parameter("curve_inside_bias").as_double(), 0.0, 0.4);
  curve_inside_error_min_ = clamp(
    this->get_parameter("curve_inside_error_min").as_double(), 0.0, 1.0);
  lane_bias_stamp_ = this->now();
}

void LineFollowerNode::setup_interfaces()
{
  cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
  stop_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(stop_cmd_topic_, 10);
  state_pub_ = this->create_publisher<std_msgs::msg::String>(line_state_topic_, 10);
  centroid_pub_ = this->create_publisher<geometry_msgs::msg::Point>(line_centroid_topic_, 10);

  image_sub_ = image_transport::create_subscription(
    this,
    image_topic_,
    std::bind(&LineFollowerNode::image_callback, this, std::placeholders::_1),
    "raw");

  start_sub_ = this->create_subscription<std_msgs::msg::Bool>(
    start_topic_, 10, std::bind(&LineFollowerNode::start_callback, this, std::placeholders::_1));

  // 岔道目标偏置：数字控制器发来 -0.5~0.5 的横向偏置（归一化），
  // 这里只负责收下来，真正平移目标点在 process_image 里做。
  lane_bias_sub_ = this->create_subscription<std_msgs::msg::Float32>(
    this->get_parameter("lane_bias_topic").as_string(), 10,
    [this](const std_msgs::msg::Float32::SharedPtr msg) {
      lane_bias_ = clamp(static_cast<double>(msg->data), -0.85, 0.85);
      lane_bias_stamp_ = this->now();
    });

  // 里程计支持路尽头转角测量和短时遮挡时的地面锥位置推算。
  odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
    this->get_parameter("road_end_odom_topic").as_string(),
    rclcpp::QoS(10),
    [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
      const auto & q = msg->pose.pose.orientation;
      // 四元数 -> yaw，避免为一个角度引入 tf2 依赖。
      const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
      const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
      const double yaw_now = std::atan2(siny_cosp, cosy_cosp);
      {
        // V3h2：用相邻两帧里程计 yaw 差分出实测角速度（比图像的质心跳动稳得多）。
        const double t_now = this->now().seconds();
        if (g_odom_yaw_t > 0.0) {
          const double dt = t_now - g_odom_yaw_t;
          if (dt > 1e-3 && dt < 0.5) {
            const double dy = std::atan2(
              std::sin(yaw_now - g_odom_yaw_prev), std::cos(yaw_now - g_odom_yaw_prev));
            g_odom_yaw_rate = 0.7 * g_odom_yaw_rate + 0.3 * (dy / dt);
          }
        }
        g_odom_yaw_prev = yaw_now;
        g_odom_yaw_t = t_now;
      }
      odom_yaw_ = yaw_now;
      odom_forward_ = msg->twist.twist.linear.x;
      odom_position_ = cv::Point2d(msg->pose.pose.position.x, msg->pose.pose.position.y);
      odom_stamp_ = this->now();
      odom_valid_ = true;
    });

  if (publish_debug_image_) {
    debug_pub_ = image_transport::create_publisher(this, debug_image_topic_);
    debug_enabled_ = true;
  }
}

void LineFollowerNode::start_callback(const std_msgs::msg::Bool::SharedPtr msg)
{
  const bool new_state = msg->data;

  if (new_state == start_enabled_) {
    return;
  }

  const bool old_state = start_enabled_;

  // 只有上一圈已经触发永久停车后，再次从 false -> true 启动，
  // 才认为开始新一圈。中途普通暂停/继续不会清零黄线计数。
  if (!old_state && new_state && permanent_stop_) {
    yellow_line_detection_count_ = 0;
    yellow_line_stop_active_ = false;
    yellow_line_latched_ = false;
    yellow_clear_frames_ = 0;
    permanent_stop_ = false;
    yellow_line_detection_time_ = this->now();

    red_left_votes_ = 0;
    red_right_votes_ = 0;
    red_turning_ = false;
    red_turn_end_time_ = this->now();

    intersection_active_ = false;
    intersection_end_time_ = this->now();
    intersection_cooldown_until_ = this->now();

    last_detection_time_ = this->now();
    last_state_ = TrackState::LOST;

    RCLCPP_INFO(
      this->get_logger(),
      "Previous lap finished. New lap reset: yellow count=0, permanent stop cleared.");
  }

  // V3e：中途中断后重启，黄线计数会带着走 —— 第一环岛会被当成第 N+1 环岛处理。
  // 这不是能自动判断的事（暂停/继续也是同一个信号），所以至少吼一声。
  if (!old_state && new_state && !permanent_stop_ && yellow_line_detection_count_ > 0) {
    RCLCPP_WARN(
      this->get_logger(),
      "Restart with an unfinished lap: yellow count stays at %d/4, so the first cone "
      "will be handled as roundabout %d. Ctrl+C and relaunch for a clean lap.",
      yellow_line_detection_count_, yellow_line_detection_count_ + 1);
  }

  start_enabled_ = new_state;

  // 暂停后清空连续弯状态，重新启动时由当前画面重新判断，避免继承旧状态。
  if (!start_enabled_) {
    g_curve_assist = CurveAssistRuntime{};
    curve_pass_default = CurveConePass{};
    first_checked_pass = CurveConePass{};
    first_cone_preview = FirstConePreview{};
    first_roundabout_pass = FirstRoundaboutConePass{};
    g_corner = CornerTurnRuntime{};
    // V3h5b：搬回起点后按空格继续时，不要沿用搬车前的转向。
    // g_motion 只在“丢线”分支里被用到，清掉之后丢失首帧会直行而不是按旧舵爬。
    g_motion = MotionRuntime{};
    g_v4_last_rl_tick = -1e9;
    g_v46_last_close_cone_tick = -1e9;
    g_v46_last_close_cone_side = 0;
    g_v46_blind_dist_m = 0.0;
    g_v46_last_step_tick = -1e9;
    g_v412_rb_yaw = {};
    g_v412_exit_until = -1e9;
    g_v412_exit_sign = 0.0;
    g_v412_exit_cooldown_until = -1e9;
    g_v412_prev_yaw = 0.0;
  }

  RCLCPP_INFO(
    this->get_logger(),
    "Start signal changed: %s -> %s",
    old_state ? "true" : "false",
    start_enabled_ ? "true" : "false");
}

void LineFollowerNode::image_callback(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
{
  cv::Mat frame_bgr;
  try {
    frame_bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
  } catch (const cv_bridge::Exception & e) {
    RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
    return;
  }

  auto result_opt = process_image(frame_bgr);

  // 偏置超时归零：数字控制器只在一小段时间内持续发偏置，
  // 断了以后车自动回到正常巡线，不需要额外的“撤销”消息。
  if (std::abs(lane_bias_) > 1e-3 &&
    (this->now() - lane_bias_stamp_).seconds() > lane_bias_timeout_)
  {
    lane_bias_ = 0.0;
  }

  if (result_opt && result_opt->line_detected) {
    // 发布归一化质心（0~1，基于整幅图像）
    double norm_x = 0.5;
    double norm_y = 0.5;
    if (frame_bgr.cols > 0 && frame_bgr.rows > 0) {
      norm_x = result_opt->centroid.x / static_cast<double>(frame_bgr.cols);
      norm_y = (static_cast<double>(result_opt->roi_top) + result_opt->centroid.y) /
        static_cast<double>(frame_bgr.rows);
      norm_x = clamp(norm_x, 0.0, 1.0);
      norm_y = clamp(norm_y, 0.0, 1.0);
    }
    publish_centroid(norm_x, norm_y);
  }

  if (!start_enabled_) {
    // 停车等待期间不累计连续弯判定，避免起步继承静止画面的旧状态。
    g_curve_assist = CurveAssistRuntime{};

    static rclcpp::Time last_log_time = this->now();
    rclcpp::Time current_time = this->now();
    if ((current_time - last_log_time).seconds() > 2.0) {
      RCLCPP_INFO(this->get_logger(), "Line follower is not started, waiting for start signal...");
      last_log_time = current_time;
    }
    // 未启动时仍保留基础调试图。
    if (result_opt && debug_enabled_) {
      publish_debug_image(msg, frame_bgr, *result_opt);
    }

    publish_cmd_vel(0.0, 0.0, true);
    return;
  }

  const auto now = this->now();

  double linear_speed = 0.0;
  double yaw_rate = 0.0;
  TrackState current_state = TrackState::LOST;
  bool publish_stop_cmd = false;

  // ============================================================
  // 红色避障检测与投票
  //
  // 这一版仍保持原来的 detect_red() 接口，但是：
  // 1) detect_red 内部区分“横向红色停车线”和“红锥”，两类都需要避障；
  // 2) 近远使用 bbox 底部位置，而不是中心点；
  // 3) soft 模式只在红色目标进入近场 + 当前行驶走廊附近时激活；
  // 4) 连续弯中的实际动态斥力在后面的控制融合区完成；
  // 5) 红色目标没有停车权限，只允许绕行和减速。
  // ============================================================
  const bool soft_red_enabled =
    this->get_parameter("enable_soft_red_avoidance").as_bool();
  const double red_soft_yaw =
    std::max(0.0, this->get_parameter("red_soft_yaw").as_double());
  const double red_near_ratio = clamp(
    this->get_parameter("red_near_ratio").as_double(), 0.0, 1.0);
  const double red_very_close_ratio = clamp(
    this->get_parameter("red_very_close_ratio").as_double(), 0.0, 1.0);
  const double red_corridor_half_width_ratio = clamp(
    this->get_parameter("red_corridor_half_width_ratio").as_double(), 0.0, 1.0);
  const double red_soft_speed =
    std::max(0.0, this->get_parameter("red_soft_speed").as_double());
  const double red_min_forward_speed =
    std::max(0.01, this->get_parameter("red_min_forward_speed").as_double());

  const double line_lost_forward_speed =
    std::max(0.01, this->get_parameter("line_lost_forward_speed").as_double());
  const double line_lost_yaw_hold_factor =
    clamp(this->get_parameter("line_lost_yaw_hold_factor").as_double(), 0.0, 1.0);

  const double tick = now.seconds();
  const bool unified_cone_guard =
    this->get_parameter("v3h15_unified_cone_guard").as_bool();
  const bool first_stage = !unified_cone_guard && (yellow_line_detection_count_ == 1);
  const bool second_checked = yellow_line_detection_count_ == 3 &&
    this->get_parameter("second_roundabout_metric_preview").as_bool();
  const bool first_checked = (first_stage &&
    this->get_parameter("first_roundabout_ground_guard").as_bool()) || second_checked;
  const bool calibrated_image = frame_bgr.cols == 640 && frame_bgr.rows == 480;
  const bool odom_fresh = odom_valid_ && (now - odom_stamp_).seconds() <= 0.25 &&
    std::isfinite(odom_position_.x) && std::isfinite(odom_position_.y) && std::isfinite(odom_yaw_);
  const double odom_cos = std::cos(odom_yaw_);
  const double odom_sin = std::sin(odom_yaw_);
  const bool first_roundabout = first_stage && !first_checked;
  if (first_stage) {
    curve_pass_default = CurveConePass{};
  }
  if (!first_checked) {
    first_checked_pass = CurveConePass{};
    first_cone_preview = FirstConePreview{};
  }
  auto & curve_pass = first_checked ? first_checked_pass : curve_pass_default;
  // V3d：blocked 超时解锁。原条件里有 !curve_pass.blocked，和置位处形成循环依赖，
  // 一旦锁停就再也清不掉（车停住后画面冻结，通道不会自己变好）。
  const double blocked_timeout = std::max(
    0.2, this->get_parameter("cone_blocked_timeout").as_double());
  const bool blocked_expired = curve_pass.blocked && curve_pass.blocked_at >= 0.0 &&
    tick - curve_pass.blocked_at > blocked_timeout;
  if (blocked_expired) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
      "[cone guard] blocked for %.1fs, drop the lock and re-evaluate", blocked_timeout);
  }
  if (first_roundabout || blocked_expired || (!curve_pass.blocked && !curve_pass.cone_odom &&
    curve_pass.rejoin_started < 0.0 && tick - curve_pass.seen > 0.65))
  {
    // 超时重置时保留 seen，让这一帧的 require_passage 仍然成立：
    // 否则守卫这一帧整个不跑，车会按巡线速度（0.35）冲一帧。
    // 保留 seen 之后，重置只等于“忘掉锁定、同一帧按当前几何重新选一次”。
    const double kept_seen = curve_pass.seen;
    curve_pass = CurveConePass{};
    if (blocked_expired && !first_roundabout) {
      curve_pass.seen = kept_seen;
    }
  }
  const double r1_cone_hold_sec = std::max(
    0.2, this->get_parameter("v3h7_cone_hold_sec").as_double());
  const bool clear_bias_on_lock =
    this->get_parameter("v3h6_clear_lane_bias_on_cone_lock").as_bool();
  auto & pass = first_roundabout_pass;
  if (!first_roundabout || (!pass.stopped && pass.blocked_since < 0 && tick - pass.seen > r1_cone_hold_sec)) {
    pass = FirstRoundaboutConePass{};
  }
  bool first_roundabout_blocked = first_roundabout && pass.blocked_since >= 0;
  bool cone_seen_now = false;
  bool first_roundabout_cone = false;
  bool guard_active = false;
  bool corridor_valid = false;
  bool early_route_valid = false;
  cv::Mat first_guard_hsv;
  double correction = 0.0;
  std::optional<cv::Point2d> cone_ground;
  double path_curvature = 0.0;
  bool observing = false;
  bool short_route = false;

  bool soft_red_active = false;
  double soft_red_yaw_bias = 0.0;

  // 每帧先清理“控制阶段”调试状态；detect_red() 会填充当前帧目标几何信息。
  g_red_avoid.in_corridor = false;
  g_red_avoid.risk = 0.0;
  g_red_avoid.very_close = false;

  if (enable_red_filter_ && result_opt && result_opt->line_detected) {
    int roi_top = result_opt->roi_top;
    int roi_bottom = result_opt->roi_bottom;
    cv::Point2d line_centroid_roi(result_opt->centroid.x, result_opt->centroid.y);

    double side_sign = 0.0;
    cv::Point2d red_center_img, div_base_img, div_target_img;
    bool red_seen = detect_red(
      frame_bgr, roi_top, roi_bottom, line_centroid_roi, side_sign,
      red_center_img, div_base_img, div_target_img);

    last_red_overlay_valid_ = red_seen;

    const bool cone = soft_red_enabled && red_seen && !g_red_avoid.is_red_line;
    cone_seen_now = cone;
    if (g_red_avoid.valid && g_red_avoid.is_red_line && g_red_avoid.bottom_ratio >= 0.35) {
      g_v4_last_rl_tick = tick;
      g_v4_last_rl_on_left = side_sign < 0.0;
    }
    const cv::Rect obstacle = cone ? g_red_avoid.bbox_img : cv::Rect();
    first_roundabout_cone = first_roundabout && cone;
    // V3h11：红锥已锁定绕行侧且进入近区（bottom >= 0.34）时，持续屏蔽 20 Hz 重发的 lane_bias，
    // 并将本帧巡线目标回退到未偏置的真实白路质心，避免数字右偏与红锥左绕正面对冲。
    if (clear_bias_on_lock && cone && g_red_avoid.bottom_ratio >= 0.34 &&
        ((first_roundabout_cone && pass.side != 0) || (!first_roundabout && curve_pass.side != 0)))
    {
      if (std::abs(lane_bias_) > 1e-3) {
        lane_bias_ = 0.0;
        result_opt->centroid = result_opt->raw_centroid;
        result_opt->error = result_opt->raw_error;
        line_centroid_roi = cv::Point2d(result_opt->centroid.x, result_opt->centroid.y);
      }
    }
    if (first_roundabout_cone) {
      if (cone && g_red_avoid.bottom_ratio >= 0.22) pass.seen = tick;
      if ((cone && g_red_avoid.bottom_ratio >= red_near_ratio) ||
          (first_roundabout_blocked || (pass.seen >= 0 && tick-pass.seen < r1_cone_hold_sec))) {
        const cv::Mat roi = frame_bgr.rowRange(roi_top, roi_bottom);
        cv::Mat hsv, blue;
        cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, cv::Scalar(90, 45, 20), cv::Scalar(140, 255, 255), blue);
        const cv::Point base(roi.cols / 2, roi.rows - 1);
        auto crosses_blue = [&](cv::Point point) {
          cv::LineIterator path(blue, base, point, 8);
          int consecutive = 0;
          for (int i = 0; i < path.count; ++i, ++path) {
            consecutive = **path ? consecutive + 1 : 0;
            if (consecutive >= std::max(4, roi.cols / 80)) return true;
          }
          return false;
        };
        const cv::Point near_point(
          std::clamp(cvRound(base.x * (1.0 + g_curve_assist.near_error)), 0, roi.cols - 1),
          std::clamp(cvRound(roi.rows * 0.75), 0, roi.rows - 1));
        const auto pixel = hsv.at<cv::Vec3b>(near_point);
        // V3h11：跨蓝检测使用未叠加 lane_bias/curve_inside_bias 的真实白路质心，
        // 避免偏置把目标点人为拉进蓝区导致误触 First roundabout cone boundary stop。
        const cv::Point raw_centroid_pt(
          std::clamp(cvRound(result_opt->raw_centroid.x), 0, roi.cols - 1),
          std::clamp(cvRound(result_opt->raw_centroid.y), 0, roi.rows - 1));
        const bool crosses = crosses_blue(raw_centroid_pt);
        first_roundabout_blocked = crosses;
        if (cone && g_curve_assist.near_valid && crosses && !crosses_blue(near_point) &&
            pixel[1] <= white_s_max_ && pixel[2] >= white_v_min_) {
          first_roundabout_blocked = false;
          result_opt->centroid = near_point;
          result_opt->error = g_curve_assist.near_error;
          line_centroid_roi = near_point;
          red_seen = detect_red(frame_bgr, roi_top, roi_bottom, line_centroid_roi,
            side_sign, red_center_img, div_base_img, div_target_img);
          RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 300,
            "Cone guard: using near road target");
        }
      }
      if (cone && g_red_avoid.bottom_ratio >= 0.22) {
        const cv::Rect box = g_red_avoid.bbox_img;
        const int y = std::min(frame_bgr.rows-1, box.br().y);
        // V3f：优先用同一份“连通域白路”的第 y 行，这样赛道外的白岛/白墙
        // 不会被当成“这一侧还有空间”。若该行在连通域里几乎是空的（蓝地正好
        // 把近处路面和锥所在那一段切断），退回本行局部重建，避免完全不量。
        cv::Mat white;
        if (result_opt && !result_opt->binary_mask.empty()) {
          const int row = std::clamp(
            y - result_opt->roi_top, 0,
            std::max(0, result_opt->binary_mask.rows - 1));
          const cv::Mat comp_row = result_opt->binary_mask.row(row);
          if (cv::countNonZero(comp_row) >= std::max(20, frame_bgr.cols / 20)) {
            white = comp_row;
          }
        }
        if (white.empty()) {
          cv::Mat row_hsv;
          cv::cvtColor(frame_bgr.row(y), row_hsv, cv::COLOR_BGR2HSV);
          cv::inRange(
            row_hsv, cv::Scalar(0,0,white_v_min_), cv::Scalar(180,white_s_max_,255), white);
        }
        const SideGapPx left = white_gap_px(white, box.x - 1, -1);
        const SideGapPx right = white_gap_px(white, box.br().x, 1);
        // 碰到图像边缘只说明“相机看不到这一侧”，不能当成“这一侧没有空间”。
        const bool left_unknown = left.hit_image_edge && left.px <= 1;
        const bool right_unknown = right.hit_image_edge && right.px <= 1;
        double cm_per_px = 0.0;
        const bool scaled = calibrated_image &&
          row_cm_per_px(y, frame_bgr.cols / 2, cm_per_px);
        const double left_cm = (left_unknown || !scaled) ? -1.0 : left.px * cm_per_px;
        const double right_cm = (right_unknown || !scaled) ? -1.0 : right.px * cm_per_px;
        const double needed_cm = std::clamp(
          this->get_parameter("cone_gap_needed_cm").as_double(), 8.0, 60.0);
        const double diff_cm = std::clamp(
          this->get_parameter("cone_gap_diff_cm").as_double(), 0.5, 20.0);
        // 标定不可用时退回原来的“锥宽 2.5 倍”判据，行为和旧版一致。
        const double needed_px = box.width * 2.5;
        const bool left_ok = !left_unknown &&
          (scaled ? left_cm >= needed_cm : left.px >= needed_px);
        const bool right_ok = !right_unknown &&
          (scaled ? right_cm >= needed_cm : right.px >= needed_px);
        int choice = 0;
        if (left_ok && !right_ok) {
          choice = 1;
        } else if (right_ok && !left_ok) {
          choice = -1;
        } else if (left_ok && right_ok) {
          const double d = left_cm - right_cm;
          if (std::abs(d) >= diff_cm) {
            choice = d > 0.0 ? 1 : -1;
          }
        }
        pass.votes = choice && choice == pass.candidate ? pass.votes+1 : 1;
        pass.candidate = choice;
        if (!pass.side && choice && pass.votes >= 3) {
          pass.side = choice;
          if (clear_bias_on_lock) {
            lane_bias_ = 0.0;
          }
          RCLCPP_INFO(get_logger(),
            "Cone gap: pass %s left=%.1f right=%.1f need=%.1f scaled=%d",
            choice>0?"left":"right", left_cm, right_cm, needed_cm,
            static_cast<int>(scaled));
        }
        pass.left_cm = left_cm;
        pass.right_cm = right_cm;
        pass.gap_tick = tick;
        if (calibrated_image) {
          pass.cone_base =
            image_to_ground(g_red_avoid.bottom_img.x, g_red_avoid.bottom_img.y - 1.0);
        } else {
          pass.cone_base.reset();
        }
        if (pass.side) side_sign = pass.side;
      }
      last_red_overlay_valid_ = red_seen;
    }
    const int center = frame_bgr.cols / 2;
    const int front = cvRound(frame_bgr.rows * 0.91);
    const int far_limit = roi_top + (roi_bottom - roi_top) / 4;
    const bool left_clipped = cone && obstacle.x <= 6;
    const bool right_clipped = cone && obstacle.br().x >= frame_bgr.cols - 6;
    const bool bottom_clipped = cone && obstacle.br().y >= roi_bottom - 2;
    if (first_checked && calibrated_image) {
      if (cone && !left_clipped && !right_clipped && !bottom_clipped) {
        cone_ground = image_to_ground(g_red_avoid.bottom_img.x, g_red_avoid.bottom_img.y - 1.0);
        if (cone_ground) cone_ground->y += 6.75;  // near base edge to approximate center
      }
      if (!curve_pass.side && !curve_pass.blocked && tick-curve_pass.cone_stamp > 1.0) {
        curve_pass.cone_odom.reset();
      }
      bool matched_cone = false;
      if (cone_ground && odom_fresh && cone_ground->y <= 110.0) {
        const auto & point = *cone_ground;
        const auto measured = odom_position_ + 0.01 * cv::Point2d(
          odom_cos * point.y + odom_sin * point.x, odom_sin * point.y - odom_cos * point.x);
        matched_cone = !curve_pass.cone_odom || cv::norm(measured-*curve_pass.cone_odom) <= 0.25;
        if (matched_cone) {
          curve_pass.cone_odom = measured;
          curve_pass.cone_stamp = tick;
        }
      }
      if (!matched_cone && odom_fresh && curve_pass.cone_odom) {
        const auto delta = 100.0 * (*curve_pass.cone_odom - odom_position_);
        cone_ground = cv::Point2d(
          odom_sin * delta.x - odom_cos * delta.y, odom_cos * delta.x + odom_sin * delta.y);
      }
    }
    const bool rear_clear = first_checked && curve_pass.cone_odom && cone_ground &&
      cone_ground->y + kConeGroundRadius < -kRearClearance;
    const int cone_exit_row = cone ? std::max(far_limit, obstacle.br().y -
      std::clamp(obstacle.height/2,16,55)) : far_limit;
    int exit_row = first_checked ? std::min(cone_exit_row, front - 80) : cone_exit_row;
    if (first_checked && cone_ground && cone_ground->y >= 25.0) {
      const auto exit_pixel = kGroundToImage * cv::Vec3d(
        0.0, cone_ground->y + kConeGroundRadius + 6.0, 1.0);
      exit_row = std::min(exit_row, std::max(far_limit, cvRound(exit_pixel[1]/exit_pixel[2])));
    }
    const double near_error = g_curve_assist.near_valid ? g_curve_assist.near_error : result_opt->error;
    const double far_error = g_curve_assist.far_valid ? g_curve_assist.far_error : result_opt->error;
    // Piecewise preview through the near and far road centers, rooted at the vehicle.
    auto road_x = [&](double t) {
      t *= double(front-exit_row)/std::max(1,front-far_limit);
      const double error = t < 0.55 ? near_error*t/0.55 :
        near_error+(far_error-near_error)*(t-0.55)/0.45;
      return center*(1.0+error);
    };
    const double v412_min_br = std::max(
      0.0, this->get_parameter("v412_cone_guard_min_bottom").as_double());
    const int v412_min_adj = std::max(
      0, static_cast<int>(this->get_parameter("v412_cone_guard_min_adj_white").as_int()));
    bool cone_on_road = cone;
    if (cone_on_road && v412_min_br > 0.0) {
      if (g_red_avoid.bottom_ratio < v412_min_br) {
        cone_on_road = false;
      } else if (v412_min_adj > 0 && g_red_avoid.bottom_ratio < 0.72 &&
                 obstacle.width > 0 && !result_opt->binary_mask.empty())
      {
        const cv::Mat & bm_chk = result_opt->binary_mask;
        const int rx0 = std::max(0, obstacle.x - 30);
        const int rx1 = std::min(bm_chk.cols, obstacle.br().x + 30);
        const int ry0 = std::max(0, (obstacle.br().y - roi_top) - 15);
        const int ry1 = std::min(bm_chk.rows, (obstacle.br().y - roi_top) + 20);
        const int adj_w = (rx1 > rx0 && ry1 > ry0) ?
          cv::countNonZero(bm_chk(cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0))) : 0;
        if (adj_w < v412_min_adj) {
          cone_on_road = false;
        }
      }
    }
    const double t_cone = clamp(double(front-obstacle.br().y)/std::max(1,front-exit_row),0.0,1.0);
    const double half = std::clamp(0.30*obstacle.width,12.0,38.0);
    const double predicted = road_x(t_cone);
    const bool threatens_path = cone_on_road && g_red_avoid.bottom_ratio >= std::max(0.22, v412_min_br) &&
      predicted >= obstacle.x-half*1.5-center*0.18 && predicted <= obstacle.br().x+half*1.5+center*0.18;
    const bool first_cone_near = first_checked && cone_on_road && (cone_ground ?
      cone_ground->y <= kConeCommitDistance : false);
    const bool require_passage = !first_roundabout &&
      ((!first_checked && threatens_path) || first_cone_near || curve_pass.blocked ||
      curve_pass.side != 0 || curve_pass.rejoin_started >= 0.0 ||
      tick - curve_pass.seen <= 0.65);
    const bool preview_only = first_checked && !require_passage && cone_on_road;
    observing = preview_only;
    if (require_passage || preview_only) {
      guard_active = require_passage;
      if (require_passage && cone_on_road) {
        curve_pass.seen = tick;
      }
      cv::Mat hsv,white;
      cv::cvtColor(frame_bgr,hsv,cv::COLOR_BGR2HSV);
      if (first_checked) first_guard_hsv = hsv;
      // V3f：多行通道的取样行在 357~437，大部分落在 ROI（167~384）之外，
      // 所以这里必须按全帧重建；但用和巡线同一条“连通域”规则，
      // 种子取车头正前方那一点（全帧坐标）。
      cv::inRange(hsv,cv::Scalar(0,0,white_v_min_),cv::Scalar(180,white_s_max_,255),white);
      if (g_white_seed_connected) {
        keep_vehicle_component(white, frame_bgr.cols / 2, front);
      }
      // ============================================================
      // V3d：环 2/3 也量“锥底单行左右自由宽度”，并把锥底换算成地面坐标。
      // 原来这一段只有多行通道（决定能不能走），侧别完全不参与转向；
      // 15:49 那轮就是“锁左绕、却在右转 0.7 rad/s”，最后正面顶到锥前 19 cm。
      // 这里复用第一环岛那套（white_gap_px + 地面标定），给后面的纯追踪用。
      // ============================================================
      if (!first_checked && cone && obstacle.width > 0 && calibrated_image) {
        const int gap_y = std::min(frame_bgr.rows - 1, obstacle.br().y);
        cv::Mat white_row = white.row(gap_y);
        const SideGapPx gl = white_gap_px(white_row, obstacle.x - 1, -1);
        const SideGapPx gr = white_gap_px(white_row, obstacle.br().x, 1);
        double cmpp = 0.0;
        if (row_cm_per_px(gap_y, frame_bgr.cols / 2, cmpp)) {
          curve_pass.left_cm = (gl.hit_image_edge && gl.px <= 1) ? -1.0 : gl.px * cmpp;
          curve_pass.right_cm = (gr.hit_image_edge && gr.px <= 1) ? -1.0 : gr.px * cmpp;
        } else {
          curve_pass.left_cm = -1.0;
          curve_pass.right_cm = -1.0;
        }
        curve_pass.gap_tick = tick;
        curve_pass.cone_base = image_to_ground(
          g_red_avoid.bottom_img.x, g_red_avoid.bottom_img.y - 1.0);
      }
      // Follow contiguous white strips up the image. A bend can move sideways
      // between rows, so allow the corridor to curve around the cone.
      // V3h14：环 2/3 同样把红色禁停区（外扩安全裕度并延展到对应侧边沿）从白路掩膜扣掉，
      // 避免走廊规划为了绕远处红锥把车带进近处红色禁停区（+30s）。
      if (g_red_avoid.red_line_detected && g_red_avoid.red_line_bbox_img.width > 0) {
        cv::Rect red_zone = g_red_avoid.red_line_bbox_img;
        if (g_v3h14_red_zone_priority) {
          const int rz_margin = std::max(
            0, cvRound(this->get_parameter("v3h14_red_zone_margin_px").as_double()));
          const int ry1 = std::max(0, red_zone.y - 10);
          const int ry2 = std::min(white.rows, red_zone.br().y + 15);
          if (red_zone.x + red_zone.width * 0.5 < center) {
            red_zone = cv::Rect(0, ry1, std::min(white.cols, red_zone.br().x + rz_margin), ry2 - ry1);
          } else {
            const int rx1 = std::max(0, red_zone.x - rz_margin);
            red_zone = cv::Rect(rx1, ry1, white.cols - rx1, ry2 - ry1);
          }
        } else if (!first_checked) {
          red_zone = cv::Rect();
        }
        if (!red_zone.empty()) {
          white(red_zone & cv::Rect(0, 0, white.cols, white.rows)).setTo(0);
        }
      }
      struct Reach { double ahead = 0.0; double curvature = 0.0; const char * reason = "cropped"; int row = -1; };
      Reach left_reach, right_reach;
      auto corridor = [&](int side, double &adjustment, double &curvature, Reach &reach) {
        // Keep alternatives at every row: the locally closest strip can dead-end at the box.
        const int spacing=std::max(4,center/40);
        const int columns=(white.cols+spacing-1)/spacing;
        constexpr double invalid=1e9;
        std::vector<double> cost(columns,invalid), offsets(columns,0), curvatures(columns,0);
        std::vector<double> clearance(columns,0);
        const int root_x = first_checked ?
          cvRound(-(kImageToGround(0,1)*front + kImageToGround(0,2))/kImageToGround(0,0)) : center;
        cost[std::clamp(root_x/spacing, 0, columns-1)]=0;
        for(int row=0;row<=20;++row) {
          const double t=row/20.0;
          const int y=cvRound(front+t*(exit_row-front));
          int radius=cvRound(half*(1.0-0.48*t));
          if (first_checked) {
            const auto a = image_to_ground(center,y);
            const auto b = image_to_ground(center+spacing,y);
            if (!calibrated_image || !a || !b) return invalid;
            radius = cvCeil(kCorridorHalfWidth * spacing / std::abs(a->x-b->x));
          }
          const int preferred=cvRound(road_x(t));
          std::vector<double> next(columns,invalid), adjusted(columns,0), next_curvature(columns,0);
          std::vector<double> next_clearance(columns,0);
          int fit = 0, cone_free = 0, on_road = 0;
          for(int col=0;col<columns;++col) {
            const int x=col*spacing;
            if(x-radius<0 || x+radius>=white.cols ||
                (row==0 && std::abs(x-root_x)>(first_checked ? 4*spacing : spacing))) continue;
            const auto point = first_checked ? image_to_ground(x,y) : std::nullopt;
            if (first_checked && !point) continue;
            ++fit;
            double cone_gap = 10.0;
            if (point && cone_ground && std::abs(point->y-cone_ground->y)<=kConeGroundRadius) {
              cone_gap = side*(cone_ground->x-point->x)-kConeGroundRadius-kCorridorHalfWidth;
              if (cone_gap < 0.0) continue;
            } else if (cone && (!first_checked || !cone_ground) && y>=obstacle.y &&
                y<=obstacle.br().y+2 &&
                (side>0 ? x+radius>=obstacle.x : x-radius<=obstacle.br().x)) continue;
            ++cone_free;
            const auto strip=white(cv::Rect(x-radius,y,2*radius+1,1));
            if(!white.at<unsigned char>(y,x) || cv::countNonZero(strip)<0.88*strip.total()) continue;

            ++on_road;
            int extra = 0;
            if (first_checked) {
              for (; extra < 3*spacing; extra += spacing) {
                const int test_radius = radius+extra+spacing;
                if (x-test_radius<0 || x+test_radius>=white.cols ||
                    cv::countNonZero(white(cv::Rect(x-test_radius,y,2*test_radius+1,1))) <
                    0.88*(2*test_radius+1)) break;
              }
            }
            const double margin = std::min(cone_gap, kCorridorHalfWidth*extra/radius);
            const double pursuit = point ? -200.0*point->x / point->dot(*point) : 0.0;
            for(int prev=std::max(0,col-4);prev<=std::min(columns-1,col+4);++prev) {
              if (cost[prev]>=invalid) continue;
              const double score=cost[prev]+std::abs(x-preferred)+0.65*spacing*std::abs(col-prev);
              const double narrowest = row == 0 ? margin : std::min(clearance[prev],margin);
              if (score-22.0*narrowest >= next[col]-22.0*next_clearance[col]) continue;
              next[col]=score;
              next_clearance[col]=narrowest;
              adjusted[col]=offsets[prev]+(row>=6 && row<=12 ? double(x-preferred)/(7*center) : 0.0);
              next_curvature[col]=curvatures[prev]+(row>=6 && row<=12 ? pursuit/7.0 : 0.0);
            }
          }
          if (first_checked) {
            const int best = static_cast<int>(std::min_element(next.begin(),next.end())-next.begin());
            if (next[best] >= invalid) {
              reach.row = row;
              reach.reason = !fit ? "image_edge" : !cone_free ? "cone_gap" :
                !on_road ? "white_width" : "disconnected";
              return invalid;
            }
            const auto target = image_to_ground(best*spacing,y);
            if (target) {
              reach.ahead = target->y-23.0;
              reach.curvature = -200.0*target->x/target->dot(*target);
              reach.reason = "open";
            }
          }
          cost.swap(next);
          offsets.swap(adjusted);
          curvatures.swap(next_curvature);
          clearance.swap(next_clearance);
        }
        size_t best = 0;
        for (size_t i = 1; i < cost.size(); ++i) {
          if (cost[i]-22.0*clearance[i] < cost[best]-22.0*clearance[best]) best = i;
        }
        adjustment=offsets[best];
        curvature=curvatures[best];
        return cost[best]-22.0*clearance[best];
      };
      double left_adjust = 0.0;
      double right_adjust = 0.0;
      constexpr double unavailable = 1e9;
      // A cropped edge cannot establish a passage on that side.
      const bool left_unknown = first_checked && left_clipped && !cone_ground;
      const bool right_unknown = first_checked && right_clipped && !cone_ground;
      double left_curvature = 0.0;
      double right_curvature = 0.0;
      const double left = left_unknown ? unavailable : corridor(1,left_adjust,left_curvature,left_reach);
      const double right = right_unknown ? unavailable : corridor(-1,right_adjust,right_curvature,right_reach);
      const bool left_valid = left < unavailable;
      const bool right_valid = right < unavailable;
      const bool locked_valid = curve_pass.side > 0 ? left_valid : right_valid;

      const int previous_side = curve_pass.side ? curve_pass.side :
        (first_cone_preview.votes >= 3 && tick-first_cone_preview.seen <= 0.25 ?
          first_cone_preview.candidate : 0);
      const int prefix_side = previous_side ? previous_side :
        (left_reach.ahead >= right_reach.ahead ? 1 : -1);
      const auto & prefix = prefix_side > 0 ? left_reach : right_reach;
      // Conservative trial allowance: measured speed, 1.2 s commanded-stop response plus 5 cm.
      const double need_cm = 5.0 + 120.0*std::max(0.12,std::abs(odom_forward_));
      short_route = first_checked && odom_fresh && std::isfinite(odom_forward_) &&
        (cone || cone_ground) && prefix.ahead >= need_cm &&
        (preview_only || previous_side != 0);
      if (short_route) path_curvature = prefix.curvature;
      if (first_checked) {
        RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),150,
          "[pass-v2] L=%s row=%d ahead=%.1f R=%s row=%d ahead=%.1f need=%.1f short=%d",
          left_reach.reason,left_reach.row,left_reach.ahead,right_reach.reason,right_reach.row,
          right_reach.ahead,need_cm,short_route);
      }
      if (preview_only) {
        const int candidate = left_valid || right_valid ? (left <= right ? 1 : -1) : 0;
        const bool continuous = tick - first_cone_preview.seen <= 0.25 &&
          candidate == first_cone_preview.candidate;
        first_cone_preview.votes = candidate == 0 ? 0 :
          (continuous ? std::min(3, first_cone_preview.votes + 1) : 1);
        first_cone_preview.candidate = candidate;
        first_cone_preview.seen = tick;
        early_route_valid = first_cone_preview.votes >= 3;
        if (early_route_valid) {
          correction = candidate > 0 ? left_adjust : right_adjust;
          path_curvature = candidate > 0 ? left_curvature : right_curvature;
          RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 160,
            "Ring 1 early route side=%d bottom=%.2f offset=%.3f",
            candidate, g_red_avoid.bottom_ratio, correction);
        }
      } else {
        const int preview_side = first_checked && cone &&
          tick - first_cone_preview.seen <= 0.25 && first_cone_preview.votes >= 3 ?
          first_cone_preview.candidate : 0;
        const bool preview_still_valid =
          (preview_side > 0 && left_valid) || (preview_side < 0 && right_valid);
        int candidate = 0;
        if ((!first_checked || cone) && !curve_pass.side && (left_valid || right_valid)) {
          candidate = preview_still_valid ? preview_side : (left <= right ? 1 : -1);
        } else if (!curve_pass.side && !left_valid && !right_valid && cone &&
          tick - curve_pass.gap_tick <= 0.25)
        {
          // V3h：两侧多行通道同时失效时，用“锥底单行自由宽度”兜底选侧。
          // 17:17 那轮 lap3 就是 left=0 right=0 且 side 一直是 0，
          // 于是 V3e 的“宽度放行”永远用不上，车永久停。
          const double need_cm = clamp(
            this->get_parameter("cone_gap_needed_cm").as_double(), 8.0, 60.0);
          const double left_gap = curve_pass.left_cm;
          const double right_gap = curve_pass.right_cm;
          if (left_gap >= need_cm && left_gap >= right_gap) {
            candidate = 1;
          } else if (right_gap >= need_cm) {
            candidate = -1;
          }
        } else if (curve_pass.side && !locked_valid && cone &&
          g_red_avoid.bottom_ratio < clamp(
            this->get_parameter("v3h16_reselect_max_bottom").as_double(), 0.30, 1.05) &&
          (this->get_parameter("cone_reselect_any_bottom").as_bool() ||
          g_red_avoid.bottom_ratio < 0.55))
        {
          // V3d：换侧不再要求 bottom<0.55。失效就是失效，锁定侧没了就换。
          if (curve_pass.side > 0 && right_valid) candidate = -1;
          if (curve_pass.side < 0 && left_valid) candidate = 1;
        }
        curve_pass.votes = candidate == 0 ? 0 :
          (candidate == curve_pass.candidate ? curve_pass.votes + 1 : 1);
        curve_pass.candidate = candidate;
        if (!curve_pass.side && preview_still_valid && candidate == preview_side) {
          curve_pass.votes = 3;
          RCLCPP_INFO(get_logger(), "Ring 1 preview confirmed on approach side=%d", candidate);
        }
        if (curve_pass.votes >= 3) {
          if (curve_pass.side != 0) {
            RCLCPP_INFO(get_logger(), "Curve cone reselect %d -> %d bottom=%.2f",
              curve_pass.side, candidate, g_red_avoid.bottom_ratio);
          }
          curve_pass.side = candidate;
          curve_pass.votes = 0;
          curve_pass.candidate = 0;
          if (clear_bias_on_lock) {
            lane_bias_ = 0.0;
          }
        }
        // V4：单行间隙错边即刻纠偏（锁定侧 < bad_cm 且对侧 >= need_cm，不拖到贴脸撞锥）
        if (this->get_parameter("v4_gap_override_wrong_side").as_bool() &&
            curve_pass.side != 0 && cone && g_red_avoid.bottom_ratio < 0.68 &&
            tick - curve_pass.gap_tick <= 0.25)
        {
          const double need_ok = this->get_parameter("v4_gap_override_need_cm").as_double();
          const double bad_max = this->get_parameter("v4_gap_override_bad_cm").as_double();
          if (curve_pass.side > 0 && curve_pass.left_cm < bad_max && curve_pass.right_cm >= need_ok) {
            RCLCPP_INFO(get_logger(), "[V4-gap-override] L->R L=%.1f R=%.1f b=%.2f",
              curve_pass.left_cm, curve_pass.right_cm, g_red_avoid.bottom_ratio);
            curve_pass.side = -1;
            curve_pass.votes = 0;
            curve_pass.candidate = 0;
            if (clear_bias_on_lock) lane_bias_ = 0.0;
          } else if (curve_pass.side < 0 && curve_pass.right_cm < bad_max && curve_pass.left_cm >= need_ok) {
            RCLCPP_INFO(get_logger(), "[V4-gap-override] R->L L=%.1f R=%.1f b=%.2f",
              curve_pass.left_cm, curve_pass.right_cm, g_red_avoid.bottom_ratio);
            curve_pass.side = 1;
            curve_pass.votes = 0;
            curve_pass.candidate = 0;
            if (clear_bias_on_lock) lane_bias_ = 0.0;
          }
        }
        corridor_valid = curve_pass.side > 0 ? left_valid :
          curve_pass.side < 0 && right_valid;
        if (first_checked && !cone && !cone_ground) corridor_valid = false;
        if (corridor_valid) {
          correction = curve_pass.side > 0 ? left_adjust : right_adjust;
          path_curvature = curve_pass.side > 0 ? left_curvature : right_curvature;
          if (rear_clear && curve_pass.rejoin_started < 0.0) {
            curve_pass.rejoin_started = tick;
            RCLCPP_INFO(get_logger(), "[cone rejoin] rear clear, side=%d ground_y=%.1fcm",
              curve_pass.side, cone_ground->y);
          }
        }
        if (first_checked) {
          RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 160,
            "[cone metric] stage=%d side=%d valid=%d cropped=%d ground=(%.1f,%.1f) visible=%d",
            yellow_line_detection_count_, curve_pass.side, corridor_valid,
            left_clipped || right_clipped || bottom_clipped,
            cone_ground ? cone_ground->x : -999.0, cone_ground ? cone_ground->y : -999.0, cone);
        }
      }
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 160,
        "Curve corridors left=%d right=%d side=%d bottom=%.2f",
        left_valid, right_valid, curve_pass.side, cone ? g_red_avoid.bottom_ratio : -1.0);
    }
    // The corridor controller handles true cones; retain baseline red-line behavior.
    if (cone && !first_roundabout) red_seen = false;

    if (red_seen) {
      last_red_center_img_ = red_center_img;
      last_div_base_img_ = div_base_img;
      last_div_target_img_ = div_target_img;

      // 图像坐标系 y 向下。detect_red() 当前叉积定义：
      // side_sign < 0 -> 红锥在当前行驶方向左侧；
      // side_sign > 0 -> 红锥在当前行驶方向右侧。
      if (side_sign < 0.0) {
        red_left_votes_++;
        red_right_votes_ = 0;
      } else {
        red_right_votes_++;
        red_left_votes_ = 0;
      }

      if (soft_red_enabled) {
        // 柔性模式不使用固定时间 red_turning_。
        red_turning_ = false;

        // 关键变化：使用红锥 bbox 的“底部”来估计近远。
        // 小红锥的中心可能还很高，但底部已经非常接近车头。
        const double red_bottom_ratio = clamp(
          g_red_avoid.bottom_ratio, 0.0, 1.0);

        const bool vote_confirmed =
          red_left_votes_ >= red_vote_frames_ ||
          red_right_votes_ >= red_vote_frames_;

        // 用红锥底部中心计算其到当前行驶方向线的横向距离。
        const cv::Point2d corridor_v = div_target_img - div_base_img;
        const cv::Point2d red_v = g_red_avoid.bottom_img - div_base_img;
        const double corridor_norm =
          std::hypot(corridor_v.x, corridor_v.y);

        double lateral_distance = 1e9;
        if (corridor_norm > 1e-6) {
          lateral_distance = std::abs(
            corridor_v.x * red_v.y - corridor_v.y * red_v.x) / corridor_norm;
        }

        const double corridor_limit =
          red_corridor_half_width_ratio * static_cast<double>(frame_bgr.cols);
        const bool red_in_corridor =
          lateral_distance <= corridor_limit;

        g_red_avoid.in_corridor = red_in_corridor;

        // 两级触发：
        // 1) 正常近场：必须在当前行驶走廊附近；
        // 2) 非常近：允许走廊判断有一定误差，避免急弯中漏掉贴脸红锥。
        const bool red_close =
          red_bottom_ratio >= red_near_ratio;
        const bool red_very_close =
          red_bottom_ratio >= red_very_close_ratio;

        if (vote_confirmed &&
            red_close &&
            (red_in_corridor || red_very_close))
        {
          soft_red_active = true;

          // 这里只记录方向符号。真正的动态斥力大小在后面根据 risk 计算。
          // 红线与红锥使用不同的基础避障角速度，但都不允许停车。
          const double base_avoid_yaw =
            g_red_avoid.is_red_line ?
            std::max(0.0, this->get_parameter("red_line_soft_yaw").as_double()) :
            (first_roundabout_cone ? 0.15 : red_soft_yaw);

          soft_red_yaw_bias =
            (side_sign < 0.0) ? -base_avoid_yaw : base_avoid_yaw;

          // 方向锁定（默认关闭）：锥子在正前方时叉积符号会来回翻转，
          // 现场 20:31 日志里 1.7 秒内 R→L→R→L 翻了 4 次，合成转向在
          // -0.02 与 -1.50 之间跳，车顶着锥磨。
          // 打开后：中心死区固定方向 + 1.5 秒保持。
          if (red_center_escape_enable_) {
            double avoid_side = (side_sign < 0.0) ? -1.0 : 1.0;
            const double dx = g_red_avoid.center_img.x -
              static_cast<double>(frame_bgr.cols) * 0.5;
            const double deadband = 0.12 * static_cast<double>(frame_bgr.cols);
            const double cfg = this->get_parameter("red_center_escape").as_double();
            if (std::abs(dx) < deadband) {
              if (cfg > 0.5) {
                avoid_side = 1.0;
              } else if (cfg < -0.5) {
                avoid_side = -1.0;
              } else {
                avoid_side = (yaw_rate < 0.0) ? -1.0 : 1.0;  // 跟着巡线往弯内躲
              }
            } else {
              avoid_side = (dx > 0.0) ? 1.0 : -1.0;
            }
            const double now_sec = now.seconds();
            if (red_close && g_red_side_hold != 0.0 && now_sec < g_red_side_hold_until) {
              avoid_side = g_red_side_hold;
            } else {
              g_red_side_hold = avoid_side;
              g_red_side_hold_until = now_sec + 1.5;
            }
            soft_red_yaw_bias = avoid_side * base_avoid_yaw;
          }
        }
      } else {
        // 旧模式：保持原固定时间控制，便于旧参数文件继续使用。
        if (red_left_votes_ >= red_vote_frames_) {
          const int dir = -1;
          red_turn_yaw_cmd_ =
            clamp(dir * red_turn_yaw_, -max_yaw_rate_, max_yaw_rate_);
          red_turning_ = true;
          red_turn_end_time_ =
            now + rclcpp::Duration::from_seconds(red_turn_duration_);
          red_left_votes_ = 0;
          red_right_votes_ = 0;
        } else if (red_right_votes_ >= red_vote_frames_) {
          const int dir = 1;
          red_turn_yaw_cmd_ =
            clamp(dir * red_turn_yaw_, -max_yaw_rate_, max_yaw_rate_);
          red_turning_ = true;
          red_turn_end_time_ =
            now + rclcpp::Duration::from_seconds(red_turn_duration_);
          red_left_votes_ = 0;
          red_right_votes_ = 0;
        }
      }
    } else {
      red_left_votes_ = 0;
      red_right_votes_ = 0;

      if (soft_red_enabled) {
        red_turning_ = false;
      } else if (now >= red_turn_end_time_) {
        red_turning_ = false;
      }
    }
  } else {
    last_red_overlay_valid_ = false;
    g_red_avoid.valid = false;
    g_red_avoid.red_line_detected = false;
    g_red_avoid.is_red_line = false;

    if (soft_red_enabled) {
      red_left_votes_ = 0;
      red_right_votes_ = 0;
      red_turning_ = false;
    }
  }

  // ============================================================
  // 黄色线计数：一条实体黄线只允许计数一次
  //
  // 第一次看到黄线：锁存 + count++ + 停车
  // 黄线持续存在：不重复计数、不重复触发
  // 连续 yellow_clear_frames_required_ 帧看不到黄色：解除锁存
  // ============================================================
  const bool yellow_detected =
    result_opt && result_opt->yellow_line_detected;

  if (yellow_detected) {
    yellow_clear_frames_ = 0;

    if (!yellow_line_latched_) {
      yellow_line_latched_ = true;
      yellow_line_detection_count_++;
      yellow_line_detection_time_ = now;

      RCLCPP_INFO(
        this->get_logger(),
        "New yellow line detected! Count: %d/%d",
        yellow_line_detection_count_,
        yellow_permanent_count_);

      if (yellow_line_detection_count_ >= yellow_permanent_count_) {
        permanent_stop_ = true;
        yellow_line_stop_active_ = false;

        RCLCPP_INFO(
          this->get_logger(),
          "Final yellow line detected. Permanent stop activated.");
      } else {
        yellow_line_stop_active_ = true;

        RCLCPP_INFO(
          this->get_logger(),
          "Temporary yellow stop activated for %.2f s.",
          yellow_stop_duration_);
      }
    }
  } else if (yellow_line_latched_) {
    yellow_clear_frames_++;

    if (yellow_clear_frames_ >= yellow_clear_frames_required_) {
      yellow_line_latched_ = false;
      yellow_clear_frames_ = 0;

      RCLCPP_INFO(
        this->get_logger(),
        "Yellow line cleared. Ready for next yellow line.");
    }
  }

  const double since_yellow_detection =
    (now - yellow_line_detection_time_).seconds();

  // ============================================================
  // 交叉口探针
  // ============================================================
  if (enable_intersection_probe_ && result_opt && result_opt->line_detected &&
    !intersection_active_ && now >= intersection_cooldown_until_ &&
    !yellow_line_stop_active_ && !permanent_stop_)
  {
    const cv::Mat & mask = result_opt->binary_mask;
    if (!mask.empty()) {
      int band_h = std::min(intersection_band_height_, mask.rows);
      if (band_h > 0) {
        cv::Rect band_rect(0, 0, mask.cols, band_h);
        cv::Mat band = mask(band_rect);
        int nonzero = cv::countNonZero(band);
        double total = static_cast<double>(band.total());
        double black_ratio =
          total > 0.0 ? 1.0 - static_cast<double>(nonzero) / total : 0.0;

        if (black_ratio >= intersection_dark_ratio_threshold_) {
          intersection_active_ = true;
          intersection_end_time_ =
            now + rclcpp::Duration::from_seconds(intersection_turn_duration_);
          intersection_cooldown_until_ =
            now + rclcpp::Duration::from_seconds(intersection_cooldown_);

          RCLCPP_INFO(
            this->get_logger(),
            "Intersection probe triggered: black_ratio=%.2f band_h=%d",
            black_ratio, band_h);
        }
      }
    }
  }

  // ============================================================
  // 基础控制：黄色停车 > 普通巡线 > 丢线低速继续
  // ============================================================
  if (permanent_stop_) {
    current_state = TrackState::YELLOW_LINE_DETECTED;
    linear_speed = 0.0;
    yaw_rate = 0.0;
    publish_stop_cmd = true;
  } else if (yellow_line_stop_active_ &&
             since_yellow_detection < yellow_stop_duration_)
  {
    current_state = TrackState::YELLOW_LINE_DETECTED;
    linear_speed = 0.0;
    yaw_rate = 0.0;
    publish_stop_cmd = true;
  } else {
    if (yellow_line_stop_active_ &&
        since_yellow_detection >= yellow_stop_duration_)
    {
      yellow_line_stop_active_ = false;
      RCLCPP_INFO(
        this->get_logger(),
        "Yellow line stop duration ended. Resuming line following.");
    }

    if (result_opt && result_opt->line_detected) {
      const auto & result = *result_opt;
      last_detection_time_ = now;
      current_state = TrackState::TRACKING;

      // V3h3（方案 A）：掩膜不可信时不再追质心，改为保持航向 yaw=0。
      // 依据 12-01 14:30 那轮：近带白占比 82.7% -> 46.5%，质心被蓝岛挤到 0.156，
      // 巡线给出 +1.44 满舵左转，把右前角甩到岛体上（压蓝 -> 跨蓝否决停车）。
      // 注意“限幅误差”在物理上无效：当时速度 0.145，实际角速度 = v/0.40 = 0.36，
      // 把误差限到 0.35 得到的指令 0.86 仍然远大于 0.36，车轮还是打满。
      // 所以这里直接不追质心：yaw=0，让车直着穿过锥与岛之间的缝。
      // 不改速度、不停车、不加状态机 —— 车一直在动，白占比恢复后立刻自动接管。
      const bool gate_on = this->get_parameter("error_gate_enable").as_bool();
      const double gate_fill = clamp(
        this->get_parameter("error_gate_near_fill").as_double(), 0.05, 1.00);
      const bool mask_gated = gate_on && result.near_fill < gate_fill;
      if (mask_gated) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 300,
          "[error-gate] nfill=%.2f err=%+.2f -> yaw=0 (hold heading)",
          result.near_fill, result.error);
      }
      const double yaw_cmd = mask_gated ? 0.0 :
        clamp(-(kp_ * result.error), -max_yaw_rate_, max_yaw_rate_);

      // V3h2：出弯回正阻尼。
      // 21:00 那轮出直角弯：误差回到 0、指令降到 -0.04，车却还在 -0.5 rad/s
      // 继续右转，转过 35° 才被拉回 → 切外线。这里只在“误差已经很小、但车
      // 还在转”的时候，按实测角速度反打一下；转弯中（|error| 大）完全不介入。
      double yaw_cmd_out = yaw_cmd;
      {
        const bool straighten_on =
          this->get_parameter("exit_straighten_enable").as_bool();
        const double max_err = clamp(
          this->get_parameter("exit_straighten_max_error").as_double(), 0.05, 0.60);
        const double arm_err = clamp(
          this->get_parameter("exit_straighten_arm_error").as_double(), 0.15, 1.00);
        const double arm_window = clamp(
          this->get_parameter("exit_straighten_arm_seconds").as_double(), 0.10, 3.00);
        const double min_rate = clamp(
          this->get_parameter("exit_straighten_min_rate").as_double(), 0.05, 1.00);
        const double gain = clamp(
          this->get_parameter("exit_straighten_gain").as_double(), 0.0, 3.0);
        const bool far_gate_on =
          this->get_parameter("exit_straighten_far_gate_enable").as_bool();
        const double far_same_max = clamp(
          this->get_parameter("exit_straighten_far_same_max").as_double(), -0.30, 0.50);
        const bool block_lane_bias =
          this->get_parameter("exit_straighten_block_lane_bias").as_bool();

        // V3h2b：武装机制。21:47 那轮直道上也一直在反打（99 次），因为判据只看
        // “误差小 + 车在转”，而 odom 角速度有 2.27 rad/s 的尖峰。现在要求
        // “真的过了弯”才武装：|error| 曾经 >= arm_err，武装后最多 arm_window 秒。
        // 直道上 |error| 到不了 arm_err → 永远不介入。
        if (std::abs(result.error) >= arm_err) {
          g_straighten_armed_until = tick + arm_window;
        }
        const bool armed = g_straighten_armed_until > tick;
        const double odom_w = clamp(g_odom_yaw_rate, -1.2, 1.2);
        // V3h8 门控：
        // 1) 数字岔道 lane_bias 激活期间禁止反打，避免对抗主动变道；
        // 2) 远带仍在沿当前转向同侧弯曲（same_dir_far > far_same_max）或不可见时禁止反打，
        //    只在远带已变直或开始反向过渡（真正出弯/S弯切换）时才介入。
        const bool bias_ok = !block_lane_bias || std::abs(lane_bias_) <= 1e-3;
        const double same_dir_far =
          (odom_w > 0.0) ? -g_curve_assist.far_error : g_curve_assist.far_error;
        const bool far_ok = !far_gate_on ||
          (g_curve_assist.far_valid && same_dir_far <= far_same_max);

        if (straighten_on && armed && odom_fresh && bias_ok && far_ok &&
          std::abs(result.error) <= max_err &&
          std::abs(odom_w) >= min_rate)
        {
          const double counter = clamp(-gain * odom_w, -0.35, 0.35);
          yaw_cmd_out = clamp(yaw_cmd + counter, -max_yaw_rate_, max_yaw_rate_);
          RCLCPP_INFO_THROTTLE(
            this->get_logger(), *this->get_clock(), 300,
            "[exit-straighten] err=%+.2f far=%+.2f odom_w=%+.2f arm=%.1fs yaw %+.2f -> %+.2f",
            result.error, g_curve_assist.far_error, odom_w,
            g_straighten_armed_until - tick, yaw_cmd, yaw_cmd_out);
        }
      }

      const double composite_err = std::abs(result.error);
      const double speed_scale =
        1.0 - speed_gain_damping_ * std::min(1.0, composite_err);
      double speed_cmd =
        clamp(target_speed_ * speed_scale, min_speed_, max_speed_);

      // 连续弯辅助只改变“特殊路段”的速度上限。
      // 普通弯仍保持原来的 70/30 目标点和 P 控制。
      if (this->get_parameter("enable_continuous_curve_assist").as_bool()) {
        const double reverse_curve_speed =
          std::max(0.0, this->get_parameter("reverse_curve_speed").as_double());
        const double sharp_curve_threshold =
          std::max(0.0, this->get_parameter("sharp_curve_threshold").as_double());
        const double sharp_curve_speed =
          std::max(0.0, this->get_parameter("sharp_curve_speed").as_double());

        if (g_curve_assist.reverse_curve_active) {
          speed_cmd = std::min(speed_cmd, reverse_curve_speed);
        } else if (g_curve_assist.curve_level >= sharp_curve_threshold) {
          speed_cmd = std::min(speed_cmd, sharp_curve_speed);
        }
      }

      linear_speed = speed_cmd;
      const double v48_kp_ref = std::max(
        0.0, this->get_parameter("v48_kp_speed_ref").as_double());
      if (v48_kp_ref > 0.0 && !mask_gated && linear_speed > v48_kp_ref &&
          std::abs(result.error) >= 0.10)
      {
        const double kp_max_m = std::max(
          1.0, this->get_parameter("v48_kp_speed_max_mult").as_double());
        const double kp_mult = clamp(linear_speed / v48_kp_ref, 1.0, kp_max_m);
        yaw_cmd_out = clamp(yaw_cmd_out * kp_mult, -max_yaw_rate_, max_yaw_rate_);
      }
      yaw_rate = yaw_cmd_out;
    } else {
      const double since_detection =
        (now - last_detection_time_).seconds();

      // V3f：丢线不再无限盲开。连通域筛选之后，车真开在蓝地上时掩膜会是空的，
      // 所以“丢线就 0.3 m/s 一直走”很危险。这里先低速爬 line_lost_stop_after 秒，
      // 之后停车；线一回来立刻恢复巡线。
      const double lost_stop_after = std::max(
        0.0, this->get_parameter("line_lost_stop_after").as_double());
      if (lost_stop_after > 0.0 && since_detection >= lost_stop_after) {
        current_state = TrackState::LOST;
        linear_speed = 0.0;
        yaw_rate = 0.0;
        publish_stop_cmd = true;
      } else {
        // 短时间沿用上一帧转向并低速前进；超过阈值只把状态标成 LOST。
        current_state =
          since_detection >= line_lost_stop_time_ ?
          TrackState::LOST : last_state_;

        linear_speed = line_lost_forward_speed;
        yaw_rate =
          g_motion.valid ?
          clamp(
            g_motion.last_yaw * line_lost_yaw_hold_factor,
            -max_yaw_rate_,
            max_yaw_rate_) :
          0.0;

        publish_stop_cmd = false;
      }
    }
  }

  // ============================================================
  // 交叉口/红色控制只有在黄色停车未激活时才能覆盖巡线
  // ============================================================
  const bool yellow_stop_now =
    permanent_stop_ ||
    (yellow_line_stop_active_ && since_yellow_detection < yellow_stop_duration_);

  if (!yellow_stop_now && intersection_active_) {
    if (now <= intersection_end_time_) {
      linear_speed = intersection_turn_speed_;
      yaw_rate = clamp(intersection_turn_yaw_rate_, -max_yaw_rate_, max_yaw_rate_);
      current_state = TrackState::TRACKING;
    } else {
      intersection_active_ = false;
    }
  }

  if (!yellow_stop_now && soft_red_enabled) {
    if (soft_red_active) {
      // ==========================================================
      // 动态红锥避障融合
      //
      // 核心原则：
      // - 红锥越近，斥力越强、速度越低；
      // - 如果巡线正在朝红锥方向转，逐步削弱这部分巡线力；
      // - 但不能把弯道转向完全清零，避免为了躲锥直接冲出白路；
      // - 连续弯远处仍限制红锥修正，越近越平滑解除限制；
      // - 极近时继续增强避让并降到最低前进速度，但绝不停车。
      // ==========================================================

      const double bottom_ratio =
        clamp(g_red_avoid.bottom_ratio, 0.0, 1.0);

      const double risk_denominator =
        std::max(1e-3, red_very_close_ratio - red_near_ratio);

      const double risk =
        clamp(
          (bottom_ratio - red_near_ratio) / risk_denominator,
          0.0,
          1.0);

      g_red_avoid.risk = risk;

      const double v3h14_close_b = clamp(
        this->get_parameter("v3h14_close_cone_bottom").as_double(), 0.25, 0.85);
      const double v3h14_close_yaw = clamp(
        this->get_parameter("v3h14_close_cone_yaw").as_double(), 0.0, max_yaw_rate_);
      const double v3h14_rz_push = clamp(
        this->get_parameter("v3h14_red_zone_push_yaw").as_double(), 0.0, max_yaw_rate_);
      const double r1_close_alpha = (first_roundabout_cone && v3h14_close_yaw > 0.0) ?
        clamp((bottom_ratio - v3h14_close_b) / 0.26, 0.0, 1.0) : 0.0;

      const double repulsion_gain =
        std::max(
          0.0,
          first_roundabout_cone ? (1.0 + 0.5 * r1_close_alpha) :
          this->get_parameter("red_repulsion_gain").as_double());

      const double lane_keep_min_factor =
        clamp(
          first_roundabout_cone ? (0.70 - 0.35 * r1_close_alpha) :
          this->get_parameter("red_lane_keep_min_factor").as_double(),
          0.0,
          1.0);

      // 红色目标最低前进速度已在 image_callback 顶部读取。

      // soft_red_yaw_bias 只用来判断红锥在左还是右。
      // < 0：红锥在左，需要向右避（angular.z 变负）
      // > 0：红锥在右，需要向左避（angular.z 变正）
      const bool red_on_left =
        soft_red_yaw_bias < 0.0;

      // 斥力只保留“大小”，方向单独处理，避免符号重复导致反向撞锥。
      double base_bias_mag = std::abs(soft_red_yaw_bias);
      if (first_roundabout_cone && r1_close_alpha > 0.0) {
        base_bias_mag = std::max(base_bias_mag, 0.15 + 0.25 * r1_close_alpha);
      }
      double repulsion_strength =
        base_bias_mag *
        (1.0 + repulsion_gain * risk);

      // 连续反向弯：
      // risk=0 时仍保持原来的 curve_bias_limit，
      // risk 越高，允许的红锥修正逐渐增大到 max_yaw_rate_。
      // 不再使用“到某个阈值突然解除”的跳变方式。
      if (g_curve_assist.reverse_curve_active) {
        const double curve_bias_limit =
          clamp(
            this->get_parameter("red_soft_curve_yaw_limit").as_double(),
            0.0,
            max_yaw_rate_);

        const double dynamic_limit =
          curve_bias_limit +
          risk * (max_yaw_rate_ - curve_bias_limit);

        repulsion_strength =
          std::min(repulsion_strength, dynamic_limit);
      }

      // 当巡线控制正在把车朝红锥方向带时，随风险增大逐步削弱。
      // risk=1 时仍至少保留 lane_keep_min_factor，防止连续弯完全失去道路约束。
      const double lane_keep_factor =
        1.0 -
        (1.0 - lane_keep_min_factor) * risk;
      const bool v52_rl_guard =
        this->get_parameter("v52_rl_opp_guard_enable").as_bool();
      double opp_scale = 1.0;
      bool opp_breach = false;
      if (g_red_avoid.is_red_line && v52_rl_guard && result_opt) {
        const double nl_rl = result_opt->near_left_cm;
        const double nr_rl = result_opt->near_right_cm;
        const double opp_cm = red_on_left ? nr_rl : nl_rl;
        const double opp_ne = red_on_left ? -result_opt->near_error : result_opt->near_error;
        if (opp_cm < 0.0 && opp_ne >= 0.22) {
          opp_scale = 0.0;
          opp_breach = true;
        } else if (opp_cm >= 0.0 && opp_cm < 16.0) {
          opp_scale = clamp((opp_cm - 11.8) / 4.2, 0.0, 1.0);
          opp_breach = opp_cm < 11.8;
        }
      }
      const double eff_repulsion = repulsion_strength * opp_scale;

      if (red_on_left) {
        // 红锥在左 -> 应向右避。
        if (yaw_rate > 0.0 && opp_scale > 0.0) {
          // 当前巡线正在向左（朝红锥）转，削弱这部分巡线力。
          yaw_rate *= lane_keep_factor;
        }
        yaw_rate -= eff_repulsion;
      } else {
        // 红锥在右 -> 应向左避。
        if (yaw_rate < 0.0 && opp_scale > 0.0) {
          // 当前巡线正在向右（朝红锥）转，削弱这部分巡线力。
          yaw_rate *= lane_keep_factor;
        }
        yaw_rate += eff_repulsion;
      }

      // V3h14-B + V4 + V5.2：红色禁停区（压到 +30s）远离角速度下限 + 对侧黑线软护边防冲界。
      if (g_red_avoid.is_red_line && v3h14_rz_push > 0.0 && bottom_ratio >= 0.25) {
        const double rz_floor = v3h14_rz_push * (0.65 + 0.35 * risk) * opp_scale;
        if (rz_floor > 1e-3) {
          if (red_on_left) {
            yaw_rate = std::min(yaw_rate, -rz_floor);
          } else {
            yaw_rate = std::max(yaw_rate, rz_floor);
          }
        }
        if (opp_breach) {
          if (red_on_left) {
            yaw_rate = std::max(yaw_rate, 0.30);
          } else {
            yaw_rate = std::min(yaw_rate, -0.30);
          }
        } else if (this->get_parameter("v4_rl_edge_safe_enable").as_bool() && result_opt) {
          const double nl_rl = result_opt->near_left_cm;
          const double nr_rl = result_opt->near_right_cm;
          const double rl_safe_cm = this->get_parameter("v4_rl_edge_safe_cm").as_double();
          if (red_on_left && nr_rl >= 0.0 && nr_rl < rl_safe_cm) {
            yaw_rate = std::max(yaw_rate, -0.05);
          } else if (!red_on_left && nl_rl >= 0.0 && nl_rl < rl_safe_cm) {
            yaw_rate = std::min(yaw_rate, 0.05);
          }
        }
        if (bottom_ratio >= 0.35) {
          g_v4_last_rl_tick = tick;
          g_v4_last_rl_on_left = red_on_left;
        }
      }

      yaw_rate =
        clamp(
          yaw_rate,
          -max_yaw_rate_,
          max_yaw_rate_);

      // 越近越慢：
      // risk=0 -> red_soft_speed
      // risk=1 -> 至少 red_min_forward_speed
      const double red_base_speed =
        g_red_avoid.is_red_line ?
        std::max(0.0, this->get_parameter("red_line_speed").as_double()) :
        (first_roundabout_cone ? 0.25 : red_soft_speed);

      // V3h2e：第一环岛红锥避障的速度地板（原来写死 0.15）。
      const double lap1_cone_floor = clamp(
        this->get_parameter("cone_lap1_speed_floor").as_double(), 0.05, 0.40);
      const double minimum_avoid_speed = first_roundabout_cone ? lap1_cone_floor : red_min_forward_speed;
      const double safe_speed =
        std::max(
          minimum_avoid_speed,
          red_base_speed * (1.0 - 0.60 * risk));

      // 红色目标只能减速，不能停车。
      // 即使非常靠近，也至少保持 red_min_forward_speed 向前运动。
      linear_speed =
        std::max(
          minimum_avoid_speed,
          std::min(linear_speed, safe_speed));

      g_red_avoid.very_close =
        bottom_ratio >= red_very_close_ratio;

      current_state = TrackState::TRACKING;

      // 逐帧记录红锥避障的决策过程（5 Hz），现场排查用。
      RCLCPP_INFO_THROTTLE(
        this->get_logger(), *this->get_clock(), 200,
        "[red] bottom=%.2f in_path=%d risk=%.2f side=%s bias=%+.2f -> yaw=%+.2f lin=%.2f",
        bottom_ratio, static_cast<int>(g_red_avoid.in_corridor), risk,
        soft_red_yaw_bias < 0.0 ? "L" : "R", soft_red_yaw_bias,
        yaw_rate, linear_speed);
    }
  } else if (!yellow_stop_now && red_turning_ && now < red_turn_end_time_) {
    // 旧红锥控制：仅在 enable_soft_red_avoidance=false 时生效。
    linear_speed = std::max(red_min_forward_speed, red_turn_linear_);
    yaw_rate = red_turn_yaw_cmd_;
    current_state = TrackState::TRACKING;
  } else if (red_turning_ && now >= red_turn_end_time_) {
    red_turning_ = false;
  }

  // ============================================================
  // 1129：锥底间隙锁定绕行侧后的方向硬约束（只作用第一环岛）
  //
  // 16:24 实跑：cone gap 在 6.09 s 就确认“过右侧”，但融合式
  //   yaw = line_yaw*(1-0.3*risk) - 0.15*(1+risk)
  // 在 line_yaw=+1.25 时，即使 risk=1 也只有 +0.575，永远翻不成右转，
  // 车被左弯带着撞向锥桶，直到跨蓝锁停。
  //
  // 这里在“绕行侧已锁定 + 锥底进入识别区”时，把合成角速度限制到锁定侧，
  // 且不等 risk 爬升，把生效点从 bottom=0.38 提前到 0.22。
  // 防跨蓝锁停（first_roundabout_blocked）在后面仍然优先。
  // ============================================================
  const double cone_lock_min_bottom = clamp(
    this->get_parameter("cone_lock_min_bottom").as_double(), 0.15, 0.70);
  const bool cone_lock_smart_gate =
    this->get_parameter("cone_lock_smart_gate").as_bool();
  bool cone_lock_needed = true;
  if (cone_lock_smart_gate && result_opt && result_opt->line_detected &&
      g_red_avoid.bbox_img.width > 0)
  {
    const double raw_cx = static_cast<double>(result_opt->raw_centroid.x);
    constexpr double kClearMarginPx = 20.0;
    if (pass.side > 0 && raw_cx < static_cast<double>(g_red_avoid.bbox_img.x) - kClearMarginPx) {
      // 白路中心已经在红锥左侧净空处，顺白路走即可，不再强行锁左转把车推进蓝色圆岛。
      cone_lock_needed = false;
    } else if (pass.side < 0 &&
               raw_cx > static_cast<double>(g_red_avoid.bbox_img.br().x) + kClearMarginPx)
    {
      // 白路中心已经在红锥右侧净空处，不再强行锁右转。
      cone_lock_needed = false;
    }
  }
  if (this->get_parameter("cone_lock_steer_enable").as_bool() &&
      !yellow_stop_now && soft_red_enabled && first_roundabout &&
      !first_roundabout_blocked && pass.side != 0 &&
      g_red_avoid.bottom_ratio >= cone_lock_min_bottom &&
      cone_lock_needed) {
    double lock_min_yaw = clamp(
      this->get_parameter("cone_lock_min_yaw").as_double(), 0.0, max_yaw_rate_);
    const double close_b = clamp(
      this->get_parameter("v3h14_close_cone_bottom").as_double(), 0.25, 0.85);
    const double close_yaw = clamp(
      this->get_parameter("v3h14_close_cone_yaw").as_double(), 0.0, max_yaw_rate_);
    if (close_yaw > lock_min_yaw && g_red_avoid.bottom_ratio >= close_b) {
      const double ramp = clamp((g_red_avoid.bottom_ratio - close_b) / 0.26, 0.0, 1.0);
      lock_min_yaw = clamp(lock_min_yaw + ramp * (close_yaw - lock_min_yaw), 0.0, max_yaw_rate_);
    }
    if (pass.side < 0) {
      // 已确认从右侧绕：合成转向必须向右。
      yaw_rate = std::min(yaw_rate, -lock_min_yaw);
    } else {
      // 已确认从左侧绕：合成转向必须向左。
      yaw_rate = std::max(yaw_rate, lock_min_yaw);
    }
    RCLCPP_INFO_THROTTLE(
      this->get_logger(), *this->get_clock(), 200,
      "[cone-lock] side=%s bottom=%.2f -> yaw=%+.2f (min %.2f)",
      pass.side < 0 ? "R" : "L", g_red_avoid.bottom_ratio, yaw_rate, lock_min_yaw);
  }

  // ============================================================
  // 路尽头右拐：全白 + 前方没有白路 → 强制右拐
  //
  // 判定条件（用 2026-11-27 19:17 现场数据标定）：
  //   近带满宽(>=0.97) 且 远带满宽(>=0.97) 且 ROI 顶部白色占比 < 0.15
  // 在这份 9 分钟录像里只有拐角那 11 帧命中，岔道口/普通弯都不会误触发。
  // 另外兜底：刚从“满宽全白”状态丢线，也当作路到头。
  //
  // 这一段放在红色避障之后、黄色安全锁之前：
  // 拐弯是路线义务动作，优先级高于红锥微调，低于黄色停车。
  // ============================================================
  const bool corner_enabled =
    this->get_parameter("enable_road_end_right_turn").as_bool();

  if (!corner_enabled) {
    if (g_corner.phase != CornerPhase::IDLE) {
      g_corner = CornerTurnRuntime{};
    }
  } else if (yellow_stop_now) {
    // 黄线停车优先级最高，停车期间不推进拐弯状态机。
    g_corner = CornerTurnRuntime{};
  } else {
    const double now_s = now.seconds();

    const double full_fill =
      clamp(this->get_parameter("road_end_full_fill").as_double(), 0.5, 1.0);
    const double top_white_max =
      clamp(this->get_parameter("road_end_top_white_max").as_double(), 0.0, 1.0);
    const int trigger_frames = std::max(
      1, static_cast<int>(this->get_parameter("road_end_trigger_frames").as_int()));
    const double turn_sign =
      this->get_parameter("road_end_turn_sign").as_double() < 0.0 ? -1.0 : 1.0;
    const double turn_yaw =
      clamp(this->get_parameter("road_end_turn_yaw").as_double(), 0.0, max_yaw_rate_);
    const double turn_speed =
      std::max(0.0, this->get_parameter("road_end_turn_speed").as_double());
    const double turn_max = std::max(
      0.2, this->get_parameter("road_end_turn_max_seconds").as_double());
    const double search_yaw =
      clamp(this->get_parameter("road_end_search_yaw").as_double(), 0.0, max_yaw_rate_);
    const double search_max = std::max(
      0.2, this->get_parameter("road_end_search_seconds").as_double());
    const double reacq_err =
      clamp(this->get_parameter("road_end_reacquire_error").as_double(), 0.05, 2.0);
    const double reacq_width =
      clamp(this->get_parameter("road_end_reacquire_width").as_double(), 0.05, 1.0);
    const int reacq_frames_need = std::max(
      1, static_cast<int>(this->get_parameter("road_end_reacquire_frames").as_int()));
    const double cooldown =
      std::max(0.0, this->get_parameter("road_end_cooldown").as_double());
    const double pre_slow_top =
      clamp(this->get_parameter("road_end_pre_slow_top_white").as_double(), 0.0, 1.0);
    const double pre_slow_speed =
      std::max(0.0, this->get_parameter("road_end_pre_slow_speed").as_double());
    const double top_drop_threshold = clamp(
      this->get_parameter("road_end_top_drop").as_double(), 0.02, 0.6);

    const bool near_ok = result_opt && result_opt->near_valid;
    const bool far_ok = result_opt && result_opt->far_valid;
    const double n_fill = result_opt ? result_opt->near_fill : 0.0;
    const double f_fill = result_opt ? result_opt->far_fill : 0.0;
    const double t_white = result_opt ? result_opt->top_white_ratio : 1.0;
    const double n_width = result_opt ? result_opt->near_run_width_ratio : 1.0;
    const double n_err = result_opt ? result_opt->near_error : 0.0;

    const bool road_end =
      near_ok && far_ok && n_fill >= full_fill && f_fill >= full_fill &&
      t_white <= top_white_max;

    // 现场第二种「路到头」特征（2026-11-28 实测）：
    // 上一帧还是一片全白(nf/ff 都满宽)，这一帧远带突然看不到白路了（ff≈0），
    // 而近带仍然满宽 —— 说明白路就在车头前面结束，只是顶部的白色占比没掉到
    // 0.15（今天实测 0.25~0.27），原来的判据差一点没触发，车就直行下路了。
    const bool wide_open = near_ok && n_fill >= full_fill && f_fill >= full_fill;
    const bool far_gone =
      near_ok && g_corner.prev_wide_open && n_fill >= 0.90 && f_fill <= 0.35;
    g_corner.prev_wide_open = wide_open;
    g_corner.far_gone_frames = far_gone ? g_corner.far_gone_frames + 1 : 0;

    // 预测式触发：全白直道上，顶部白色占比突然掉一截。
    // 现场 2026-11-28：直道 top≈0.45，进拐角前 1.4 s 掉到 0.31，比远带塌陷早得多。
    if (wide_open) {
      if (t_white > g_corner.top_peak || (now_s - g_corner.top_peak_time) > 0.6) {
        g_corner.top_peak = t_white;
        g_corner.top_peak_time = now_s;
      }
    }
    const bool top_drop =
      wide_open && (g_corner.top_peak - t_white) >= top_drop_threshold;
    if (top_drop) {
      g_corner.top_peak = t_white;
      g_corner.top_peak_time = now_s;
    }
    g_corner.top_drop_frames = top_drop ? g_corner.top_drop_frames + 1 : 0;

    g_corner.road_end_frames = road_end ? g_corner.road_end_frames + 1 : 0;
    if (far_gone ||
      (n_fill >= full_fill && t_white <= top_white_max + 0.06))
    {
      g_corner.last_road_end_time = now_s;
    }

    const bool reacquired =
      near_ok && n_width <= reacq_width && std::abs(n_err) <= reacq_err;

    if (g_corner.phase == CornerPhase::IDLE) {
      // 兜底：刚刚还在“前方没白路”的状态，突然整条线丢了，也按路到头处理。
      // 直道上偶发丢线时 top_white 通常还在 0.3 以上，不会走到这里。
      const bool lost_at_road_end =
        !near_ok && (now_s - g_corner.last_road_end_time) <= 0.6;
      // V3d：预测式触发收紧。原来 top_drop 只要 1 帧就把车拐走，
      // 2026-11-30 15:51 那轮在一片宽白区（top=0.59，离 0.15 很远）被误触发，
      // 白转 32°。这里要求连续 N 帧，并且顶部白色占比确实已经降到阈值以下。
      const int top_drop_need = std::max(
        1, static_cast<int>(this->get_parameter("road_end_top_drop_frames").as_int()));
      const double top_confirm = clamp(
        this->get_parameter("road_end_top_white_confirm").as_double(), 0.0, 1.0);
      const bool tilt_confirmed =
        g_corner.top_drop_frames >= top_drop_need && t_white <= top_confirm;
      // V3g：路尽头自动右拐只在黄线 2 之后才允许。
      // 17:05 那轮在黄线 1 之后的环岛入口（一片宽白、顶部已经是蓝地）被
      // nfill=1.00 ffill=1.00 top=0.07 误判成“路到头”，强转右 28°，
      // 车就进了环岛绕圈、再也出不来。这个右拐本来是给黄线 2 之后的岔路用的。
      // V3h：再加一个上界 —— 只在“黄线 2 之后、黄线 3 之前”这一段允许。
      // 17:17 那轮在第二环岛（黄线 3 之后）又误触发了一次，把车转了 120° 再
      // 原地找路失败停车，也就是“走回头路”。
      const int road_end_min_lap = std::max(
        1, static_cast<int>(
          this->get_parameter("road_end_min_yellow_count").as_int()));
      const int road_end_max_lap = std::max(
        road_end_min_lap, static_cast<int>(
          this->get_parameter("road_end_max_yellow_count").as_int()));
      const bool road_end_allowed =
        yellow_line_detection_count_ >= road_end_min_lap &&
        yellow_line_detection_count_ <= road_end_max_lap;
      const bool trigger =
        road_end_allowed &&
        (g_corner.road_end_frames >= trigger_frames ||
        tilt_confirmed ||
        g_corner.far_gone_frames >= 1 || lost_at_road_end) &&
        now_s >= g_corner.cooldown_until;

      if (trigger) {
        g_corner.phase = CornerPhase::COMMIT;
        g_corner.commit_until = now_s + turn_max;
        g_corner.commit_start_time = now_s;
        g_corner.commit_start_yaw = odom_yaw_;
        g_corner.commit_yaw_valid =
          odom_valid_ && (now - odom_stamp_).seconds() <= 0.5;
        g_corner.reacquire_frames = 0;
        g_corner.trigger_count++;
        RCLCPP_WARN(
          this->get_logger(),
          "Road end detected (nfill=%.2f ffill=%.2f top=%.2f far_gone=%d) -> commit %s turn up to %.1fs",
          n_fill, f_fill, t_white, static_cast<int>(far_gone),
          turn_sign < 0.0 ? "RIGHT" : "LEFT", turn_max);
      } else if (near_ok && n_fill >= full_fill && t_white <= pre_slow_top) {
        // 已经全白而且正前方开始变暗：先减速，给拐弯留时间。
        linear_speed = std::min(linear_speed, pre_slow_speed);
      }
    }

    if (g_corner.phase == CornerPhase::COMMIT) {
      linear_speed = turn_speed;
      yaw_rate = turn_sign * turn_yaw;
      current_state = TrackState::TRACKING;
      publish_stop_cmd = false;

      const double turn_degrees = std::max(
        10.0, this->get_parameter("road_end_turn_degrees").as_double());
      const double turn_seconds = std::max(
        0.2, this->get_parameter("road_end_turn_seconds").as_double());
      const double strict_width = clamp(
        this->get_parameter("road_end_reacquire_strict_width").as_double(), 0.05, 1.0);
      const double strict_error = clamp(
        this->get_parameter("road_end_reacquire_strict_error").as_double(), 0.05, 2.0);

      // 用里程计累计“已经转过多少度”来收口；没有里程计时退回按时间收口。
      const bool odom_ok =
        g_corner.commit_yaw_valid && odom_valid_ &&
        (now - odom_stamp_).seconds() <= 0.3;
      double turned_abs = 0.0;
      if (odom_ok) {
        double delta = odom_yaw_ - g_corner.commit_start_yaw;
        while (delta > M_PI) {
          delta -= 2.0 * M_PI;
        }
        while (delta < -M_PI) {
          delta += 2.0 * M_PI;
        }
        turned_abs = std::abs(delta);
      }
      const double elapsed = now_s - g_corner.commit_start_time;
      const double turn_seconds_max = std::max(
        turn_seconds, this->get_parameter("road_end_turn_seconds_max").as_double());
      // 里程计角度没到 85° 也必须按时间强制收口：
      // 2026-11-28 实测，车其实已经转到位（画面正对右侧弯道），
      // 但底盘上报的 yaw 变化没到 85°，于是 COMMIT 一直跑到 2.5 s，
      // 转过头之后再进 SEARCH，最后停在红色禁行区前面。
      const bool turned_enough =
        (odom_ok && turned_abs >= turn_degrees * M_PI / 180.0) ||
        (elapsed >= turn_seconds_max);

      // 只有确实看到“窄路”才允许提前结束，避免宽路口又把 COMMIT 提前断掉。
      const bool strict_reacquired =
        near_ok && n_width <= strict_width && std::abs(n_err) <= strict_error;
      g_corner.reacquire_frames =
        strict_reacquired ? g_corner.reacquire_frames + 1 : 0;

      if (g_corner.reacquire_frames >= reacq_frames_need) {
        g_corner.phase = CornerPhase::IDLE;
        g_corner.road_end_frames = 0;
        g_corner.cooldown_until = now_s + cooldown;
        RCLCPP_INFO(
          this->get_logger(),
          "Road end turn done early: narrow road seen (near_err=%.2f width=%.2f).",
          n_err, n_width);
      } else if (turned_enough) {
        if (near_ok) {
          g_corner.phase = CornerPhase::IDLE;
          g_corner.road_end_frames = 0;
          g_corner.cooldown_until = now_s + cooldown;
          if (odom_ok) {
            RCLCPP_INFO(
              this->get_logger(),
              "Road end turn complete: %.0f deg in %.2fs, resume line following.",
              turned_abs * 180.0 / M_PI, elapsed);
          } else {
            RCLCPP_INFO(
              this->get_logger(),
              "Road end turn complete: %.2fs (no odom, time based), resume line following.",
              elapsed);
          }
        } else {
          g_corner.phase = CornerPhase::SEARCH;
          g_corner.search_until = now_s + search_max;
          if (odom_ok) {
            RCLCPP_WARN(
              this->get_logger(),
              "Road end turn %.0f deg but no line yet, rotate-search in place.",
              turned_abs * 180.0 / M_PI);
          } else {
            RCLCPP_WARN(
              this->get_logger(),
              "Road end turn %.2fs (no odom) but no line yet, rotate-search in place.",
              elapsed);
          }
        }
      } else if (elapsed >= turn_max) {
        g_corner.phase = CornerPhase::SEARCH;
        g_corner.search_until = now_s + search_max;
        RCLCPP_WARN(
          this->get_logger(),
          "Road end turn: no line after %.1fs, rotate-search in place.", turn_max);
      }
    } else if (g_corner.phase == CornerPhase::SEARCH) {
      // 原地慢转找路：只转不走，避免继续冲出赛道。
      linear_speed = 0.0;
      yaw_rate = turn_sign * search_yaw;
      current_state = TrackState::TRACKING;
      publish_stop_cmd = false;

      g_corner.reacquire_frames = reacquired ? g_corner.reacquire_frames + 1 : 0;

      if (g_corner.reacquire_frames >= reacq_frames_need) {
        g_corner.phase = CornerPhase::IDLE;
        g_corner.road_end_frames = 0;
        g_corner.cooldown_until = now_s + cooldown;
        RCLCPP_INFO(this->get_logger(), "Road end search reacquired the line.");
      } else if (now_s >= g_corner.search_until) {
        g_corner.phase = CornerPhase::DONE;
        RCLCPP_ERROR(
          this->get_logger(),
          "Road end search failed: stop and wait for manual recovery.");
      }
    } else if (g_corner.phase == CornerPhase::DONE) {
      // 找不回白路就停住，不再盲目前进（原版就是这里冲出赛道的）。
      linear_speed = 0.0;
      yaw_rate = 0.0;
      current_state = TrackState::LOST;
      publish_stop_cmd = true;

      // 但不要死锁：如果白路重新出现在视野里（人工摆正、或者刚好在边上），
      // 连续确认几帧后自动恢复巡线，不需要重启程序。
      g_corner.reacquire_frames =
        reacquired ? g_corner.reacquire_frames + 1 : 0;
      if (g_corner.reacquire_frames >= reacq_frames_need) {
        g_corner.phase = CornerPhase::IDLE;
        g_corner.road_end_frames = 0;
        g_corner.cooldown_until = now_s + cooldown;
        RCLCPP_INFO(
          this->get_logger(),
          "Road end stopped state cleared: line is back, resume following.");
      }
    }

    // 拐弯期间广播专用状态："road_end_turn"。
    // detection_turn_controller 收到后会静默数字触发，避免数字识别在拐角
    // 抢走 cmd_mux 的高优先级（实测 19:17:51 在拐角误触发过一次 "2"）。
    if (g_corner.phase == CornerPhase::COMMIT ||
      g_corner.phase == CornerPhase::SEARCH)
    {
      std_msgs::msg::String corner_state;
      corner_state.data = "road_end_turn";
      state_pub_->publish(corner_state);
    }
  }

  // ============================================================
  // 最终安全锁：黄色停车拥有最高优先级，任何后续控制都不能覆盖
  // ============================================================
  if (permanent_stop_ ||
      (yellow_line_stop_active_ && since_yellow_detection < yellow_stop_duration_))
  {
    current_state = TrackState::YELLOW_LINE_DETECTED;
    linear_speed = 0.0;
    yaw_rate = 0.0;
    publish_stop_cmd = true;
  }

  if (first_roundabout && !yellow_stop_now) {
    if (first_roundabout_blocked) {
      if (pass.blocked_since < 0.0) pass.blocked_since = tick;
      linear_speed = std::min(linear_speed, 0.10);
      yaw_rate = pass.trusted_yaw;
      if (!pass.stopped && tick - pass.blocked_since >= 0.20) {
        pass.stopped = true;
        pass.stopped_at = tick;
        RCLCPP_WARN(get_logger(), "First roundabout cone boundary stop");
      }
    } else {
      pass.blocked_since = -1.0;
      if (result_opt && result_opt->line_detected) pass.trusted_yaw = yaw_rate;
    }
    if (pass.stopped) {
      // V3b：停车不再是终态。车停住后画面冻结，判据永远不再变好，
      // 所以停稳 0.8 s 后直线后退一段，清掉本轮选侧结果重新评估。
      const bool backup_enable =
        this->get_parameter("cone_backup_enable").as_bool();
      const int backup_max =
        std::max(0, static_cast<int>(this->get_parameter("cone_backup_max").as_int()));
      const double backup_seconds =
        std::max(0.0, this->get_parameter("cone_backup_seconds").as_double());
      const double backup_speed =
        std::min(0.0, this->get_parameter("cone_backup_speed").as_double());
      if (pass.stopped_at < 0.0) {
        pass.stopped_at = tick;
      }
      if (backup_enable && pass.backup_until < 0.0 && pass.recoveries < backup_max &&
        backup_seconds > 0.0 && tick - pass.stopped_at >= 0.80)
      {
        pass.backup_until = tick + backup_seconds;
        pass.recoveries += 1;
        // 注意：cmd_mux 的 stop 窗口是 0.5 s，后退的前 0.5 s 会被它挡掉，
        // 所以 cone_backup_seconds 要比想要的后退时间长 0.5 s。
        RCLCPP_WARN(get_logger(),
          "Cone stop recovery %d/%d: backing up %.2f m/s for %.1f s",
          pass.recoveries, backup_max, backup_speed, backup_seconds);
      }
      if (pass.backup_until >= 0.0 && tick < pass.backup_until) {
        linear_speed = backup_speed;
        yaw_rate = 0.0;
        publish_stop_cmd = false;
      } else {
        linear_speed = yaw_rate = 0.0;
        publish_stop_cmd = true;
        if (pass.backup_until >= 0.0) {
          // 后退结束：忘掉这一轮的锁定，从头再选一次侧。
          const int recoveries = pass.recoveries;
          pass = FirstRoundaboutConePass{};
          pass.recoveries = recoveries;
          RCLCPP_INFO(get_logger(), "Cone stop recovery done: re-evaluating the pass side");
        }
      }
    }
  }

  const bool preview_steering = early_route_valid && !publish_stop_cmd &&
    current_state == TrackState::TRACKING && linear_speed > 0.0;
  const bool v4_rl_priority_block =
    this->get_parameter("v4_rl_edge_safe_enable").as_bool() && g_red_avoid.is_red_line;
  if (!first_roundabout && !yellow_stop_now && !v4_rl_priority_block &&
    (guard_active || curve_pass.blocked || curve_pass.side || observing || preview_steering))
  {
    const double road_yaw = yaw_rate;
    const double adjustment = preview_steering ?
      clamp(kp_ * correction, -0.20, 0.20) : kp_ * correction;
    // V3h2e + V4.11：绕锥期速度（近锥严守 ring23_corridor_speed=0.12；远锥且两侧安全时保持 v47_far_corridor_speed）
    double corridor_speed = clamp(
      this->get_parameter("ring23_corridor_speed").as_double(), 0.05, 0.40);
    const double v47_far_corr =
      this->get_parameter("v47_far_corridor_speed").as_double();
    if (v47_far_corr > corridor_speed) {
      const bool cone_far_ok = !cone_seen_now || g_red_avoid.bottom_ratio < 0.48;
      const double nl_c = result_opt ? result_opt->near_left_cm : -1.0;
      const double nr_c = result_opt ? result_opt->near_right_cm : -1.0;
      const bool edge_safe_c = (nl_c < 0.0 || nl_c >= 14.0) && (nr_c < 0.0 || nr_c >= 14.0);
      if (cone_far_ok && edge_safe_c) {
        corridor_speed = clamp(v47_far_corr, corridor_speed, 0.40);
      }
    }
    const double proposed_speed = std::min(linear_speed, preview_steering ? 0.18 :
      (short_route && !corridor_valid ? 0.08 : corridor_speed));
    double requested_yaw = road_yaw - adjustment;
    if (first_checked && (preview_steering || short_route || corridor_valid)) {
      // Approximate steering limit used in the test profile. Convert curvature to yaw rate.
      requested_yaw = proposed_speed * clamp(path_curvature, -4.0, 4.0);
      if (curve_pass.rejoin_started >= 0.0) {
        const double blend = clamp((tick-curve_pass.rejoin_started)/0.45,0.0,1.0);
        requested_yaw = (1.0-blend)*curve_pass.last_path_yaw + blend*road_yaw;
      }
    }
    const double proposed_yaw = clamp(requested_yaw, -max_yaw_rate_, max_yaw_rate_);
    bool cone_risk = false;
    if (first_checked && cone_ground && proposed_speed > 0.0) {
      // Estimate the body rectangle along the proposed low-speed arc.
      for (double dt : {0.0, 0.15, 0.30, 0.45}) {
        const double theta = proposed_yaw * dt;
        const double advance = proposed_speed * 100.0 * dt;
        const double x = cone_ground->x + advance*std::sin(theta*0.5);
        const double y = cone_ground->y - advance*std::cos(theta*0.5);
        const double right = x*std::cos(theta) + y*std::sin(theta);
        const double forward = -x*std::sin(theta) + y*std::cos(theta);
        const double lateral_gap = std::max(0.0, std::abs(right)-kCorridorHalfWidth);
        const double along_gap = forward-clamp(forward,-kRearClearance,23.0);
        if (std::hypot(lateral_gap,along_gap) < kConeGroundRadius) {
          cone_risk = true;
          break;
        }
      }
    }
    bool ground_risk = false;
    if (first_checked && !first_guard_hsv.empty() && proposed_speed > 0.0) {
      // A4 ground calibration: X right, Y forward from rear axle, centimeters.
      // Preview only the visible ground ahead. The camera cannot see the wheels.

      ground_risk = first_guard_hsv.cols != 640 || first_guard_hsv.rows != 480;
      if (!ground_risk) {
        for (double lateral : {-9.5, 0.0, 9.5}) {
          int consecutive_blue = 0;
          for (double ahead : {35.0, 40.0, 45.0, 50.0}) {
            const double dt = (ahead - 35.0) * 0.02;
            const double theta = proposed_yaw * dt;
            const double advance = proposed_speed * 100.0 * dt;
            const double ground_x = lateral * std::cos(theta) -
              ahead * std::sin(theta) - advance * std::sin(theta * 0.5);
            const double ground_y = lateral * std::sin(theta) +
              ahead * std::cos(theta) + advance * std::cos(theta * 0.5);
            const cv::Vec3d point = kGroundToImage * cv::Vec3d(ground_x, ground_y, 1.0);
            if (std::abs(point[2]) < 1e-8) {
              consecutive_blue = 0;
              continue;
            }
            const int u = cvRound(point[0] / point[2]);
            const int v = cvRound(point[1] / point[2]);
            if (u < 0 || u >= first_guard_hsv.cols || v < 0 || v >= first_guard_hsv.rows) {
              consecutive_blue = 0;
              continue;
            }
            const auto pixel = first_guard_hsv.at<cv::Vec3b>(v,u);
            const bool blue = pixel[0] >= 90 && pixel[0] <= 140 && pixel[1] >= 45 && pixel[2] >= 20;
            consecutive_blue = blue ? consecutive_blue + 1 : 0;
            if (consecutive_blue >= 2) {
              ground_risk = true;
              break;
            }
          }
          if (ground_risk) break;
        }
      }
      if (ground_risk) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 300, "Ring 1 ground preview stop");
      }
    }
    // ============================================================
    // V3e：环 2/3 放行判据加一条“锁定侧单行自由宽度够”。
    // 多行 88%×23 cm 通道在夹点处几乎必然失效（15:49 与 16:25 lap3 都是
    // left=0 right=0），而车真正需要的是单行 22 cm 自由宽度。
    // 传向仍然由后面的 ring23-pursuit 接管，这里只决定“要不要停”。
    // ============================================================
    const double locked_gap_cm = curve_pass.side > 0 ? curve_pass.left_cm :
      (curve_pass.side < 0 ? curve_pass.right_cm : -1.0);
    const double gap_gate_need_cm = clamp(
      this->get_parameter("cone_gap_needed_cm").as_double(), 8.0, 60.0);
    const bool gap_gate_ok =
      this->get_parameter("ring23_gap_gate_enable").as_bool() &&
      !first_checked && curve_pass.side != 0 && tick - curve_pass.gap_tick <= 0.25 &&
      locked_gap_cm >= gap_gate_need_cm;
    if (gap_gate_ok && !corridor_valid) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 300,
        "[ring23-gapgate] locked side gap %.1fcm >= %.1fcm, corridor failed but continue",
        locked_gap_cm, gap_gate_need_cm);
    }
    const bool can_continue = !publish_stop_cmd &&
      (corridor_valid || preview_steering || short_route || gap_gate_ok) &&
      !ground_risk && !cone_risk && current_state == TrackState::TRACKING;
    if (!observing) {
      // V3e 修正：V3d 只读了 blocked_at 却忘了赋值，超时解锁永远不触发。
      if (!can_continue && !curve_pass.blocked) {
        curve_pass.blocked_at = tick;
      }
      curve_pass.blocked = !can_continue;
    }
    if (can_continue) {
      yaw_rate = proposed_yaw;
      linear_speed = proposed_speed;
      if (first_checked && !preview_steering && curve_pass.rejoin_started < 0.0) {
        curve_pass.last_path_yaw = proposed_yaw;
      }
      if (first_checked && curve_pass.rejoin_started >= 0.0 &&
        tick - curve_pass.rejoin_started >= 0.45)
      {
        RCLCPP_INFO(get_logger(), "[cone rejoin] completed");
        curve_pass = CurveConePass{};
        first_cone_preview = FirstConePreview{};
      }
    } else {
      // A past side lock does not prove that the current corridor is still open.
      //
      // V3h4（P0）：不再一票硬停。判据不通过时先慢爬 creep_seconds，让画面变化、
      // 判据有机会恢复；超时或真会撞（cone_risk/ground_risk）才停。
      // 12-01 14:50 那轮就是硬停 -> 画面冻结 -> 判据永不恢复 -> blocked 超时还把
      // side 清成 0 -> 永久停死。
      const bool creep_on =
        this->get_parameter("ring23_creep_enable").as_bool();
      const double creep_speed = clamp(
        this->get_parameter("ring23_creep_speed").as_double(), 0.0, 0.20);
      const double creep_seconds = std::max(
        0.0, this->get_parameter("ring23_creep_seconds").as_double());
      const double stuck_seconds =
        curve_pass.blocked_at >= 0.0 ? tick - curve_pass.blocked_at : 0.0;

      if (creep_on && creep_speed > 0.0 && !ground_risk && !cone_risk &&
        stuck_seconds < creep_seconds)
      {
        linear_speed = creep_speed;
        const double creep_road_mult = clamp(
          this->get_parameter("v3h15_creep_road_mult").as_double(), 0.2, 1.0);
        yaw_rate = clamp(creep_road_mult * road_yaw, -max_yaw_rate_, max_yaw_rate_);
        const double creep_side_yaw = clamp(
          this->get_parameter("ring23_creep_side_yaw").as_double(), 0.0, max_yaw_rate_);
        const bool creep_guard =
          this->get_parameter("v3h13_creep_boundary_guard").as_bool();
        const double creep_guard_err = clamp(
          this->get_parameter("v3h13_creep_guard_near_err").as_double(), 0.10, 0.90);
        const double creep_guard_mult = clamp(
          this->get_parameter("v3h13_creep_guard_road_mult").as_double(), 0.10, 1.00);
        bool allow_creep_push = true;
        bool boundary_emergency = false;
        if (creep_guard && curve_pass.side != 0) {
          const double ne = g_curve_assist.near_valid ? g_curve_assist.near_error : 0.0;
          const double raw_cx = (result_opt && result_opt->line_detected) ?
            static_cast<double>(result_opt->raw_centroid.x) : 320.0;
          constexpr double kCreepClearMarginPx = 20.0;
          if (curve_pass.side < 0) {
            if (ne <= -creep_guard_err) {
              allow_creep_push = false;
              boundary_emergency = true;
            } else if (g_red_avoid.bbox_img.width > 0 &&
                       raw_cx > static_cast<double>(g_red_avoid.bbox_img.br().x) + kCreepClearMarginPx)
            {
              allow_creep_push = false;
            }
          } else {
            if (ne >= creep_guard_err) {
              allow_creep_push = false;
              boundary_emergency = true;
            } else if (g_red_avoid.bbox_img.width > 0 &&
                       raw_cx < static_cast<double>(g_red_avoid.bbox_img.x) - kCreepClearMarginPx)
            {
              allow_creep_push = false;
            }
          }
        }
        const bool v4_allow_creep_side =
          !this->get_parameter("v4_no_phantom_creep").as_bool() ||
          (cone_seen_now && g_red_avoid.bottom_ratio >= 0.22);
        if (creep_side_yaw > 0.0 && curve_pass.side != 0 && allow_creep_push && v4_allow_creep_side) {
          yaw_rate = curve_pass.side > 0 ?
            std::max(yaw_rate, creep_side_yaw) : std::min(yaw_rate, -creep_side_yaw);
        } else if (creep_guard && boundary_emergency) {
          yaw_rate = clamp(creep_guard_mult * road_yaw, -max_yaw_rate_, max_yaw_rate_);
        }
        publish_stop_cmd = false;
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 300,
          "[ring23-creep] corridor invalid %.1fs/%.1fs -> v=%.2f w=%+.2f (creep)",
          stuck_seconds, creep_seconds, linear_speed, yaw_rate);
      } else {
        linear_speed = 0.0;
        yaw_rate = 0.0;
        publish_stop_cmd = true;
      }
    }
    RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),160,
      "Curve cone side=%d clear=%d cone_overlap=%d road_w=%.3f offset=%.3f final_v=%.3f final_w=%.3f",
      curve_pass.side,corridor_valid,cone_risk,road_yaw,correction,linear_speed,yaw_rate);
  }

  // ============================================================
  // V3d：环 2/3 的纯追踪 —— 让“侧别”直接接管转向
  //
  // 原来环 2/3 的 side 只决定“能不能走”，转向完全听巡线的：
  // 15:49 那轮质心从画面中心漂到 0.64（锥把白路切成两块、右侧那块更宽），
  // 巡线就以 -0.7 rad/s 把车带向锥，最后正面顶在锥前 19 cm。
  // 这里把目标点定在“锁定侧的自由间隙中点”，按几何反算曲率。
  // 只有 guard 决定继续走（!publish_stop_cmd）时才接管，停车优先级不变。
  // ============================================================
  const double pursuit_max_y = std::max(
    25.0, this->get_parameter("ring23_pursuit_max_y_cm").as_double());
  const double pursuit_clear_x = std::max(
    0.0, this->get_parameter("ring23_pursuit_clear_x_cm").as_double());
  const double pursuit_cap_offset = std::max(
    0.0, this->get_parameter("ring23_pursuit_max_cone_offset_cm").as_double());
  const bool v4_pursuit_req_cone =
    this->get_parameter("v4_pursuit_require_cone").as_bool();
  const double v46_blind_arm_x =
    this->get_parameter("v46_blind_arm_max_lat_cm").as_double();
  const double v46_blind_arm_br =
    this->get_parameter("v46_blind_arm_min_br").as_double();
  if (cone_seen_now && g_red_avoid.bottom_ratio >= v46_blind_arm_br && curve_pass.side != 0) {
    bool arm_ok = true;
    if (curve_pass.cone_base.has_value() && v46_blind_arm_x < 50.0) {
      const double lat_arm = curve_pass.side > 0 ?
        curve_pass.cone_base->x : -curve_pass.cone_base->x;
      arm_ok = lat_arm < v46_blind_arm_x;
    }
    if (arm_ok) {
      g_v46_last_close_cone_tick = tick;
      g_v46_last_close_cone_side = curve_pass.side;
      g_v46_blind_dist_m = 0.0;
    }
  }
  if (this->get_parameter("ring23_pursuit_enable").as_bool() &&
      !first_roundabout && !yellow_stop_now && soft_red_enabled &&
      !publish_stop_cmd && (!v4_pursuit_req_cone || cone_seen_now) &&
      curve_pass.side != 0 && curve_pass.cone_base &&
      curve_pass.cone_base->y <= pursuit_max_y &&
      std::abs(curve_pass.cone_base->x) <=
        std::max(5.0, this->get_parameter("ring23_pursuit_max_offset_cm").as_double()) &&
      tick - curve_pass.gap_tick <= 0.25 && linear_speed > 0.0)
  {
    const bool pass_left = curve_pass.side > 0;
    const bool lane_turns_away = (pass_left && yaw_rate >= 0.0) || (!pass_left && yaw_rate <= 0.0);
    const double cb_x = curve_pass.cone_base->x;
    const double cb_y = curve_pass.cone_base->y;
    bool laterally_clear = pursuit_clear_x > 0.0 && lane_turns_away &&
      (pass_left ? cb_x >= pursuit_clear_x : cb_x <= -pursuit_clear_x);
    const double v4_hard_clear =
      this->get_parameter("v4_pursuit_hard_clear_x_cm").as_double();
    if (!laterally_clear && v4_hard_clear > 0.0 && cb_y >= 42.0 &&
        (pass_left ? cb_x >= v4_hard_clear : cb_x <= -v4_hard_clear))
    {
      laterally_clear = true;
    }
    const double v4_ne_guard =
      this->get_parameter("v4_pursuit_near_err_guard").as_double();
    if (!laterally_clear && v4_ne_guard > 0.0 && result_opt && result_opt->near_valid) {
      const double ne_p = result_opt->near_error;
      if ((!pass_left && ne_p <= -v4_ne_guard && (cb_x <= -11.0 || cb_y >= 54.0)) ||
          (pass_left && ne_p >= v4_ne_guard && (cb_x >= 11.0 || cb_y >= 54.0)))
      {
        laterally_clear = true;
      }
    }
    const double gap_cm = pass_left ? curve_pass.left_cm : curve_pass.right_cm;
    const double v46_headon_yaw = std::max(
      0.0, this->get_parameter("v46_headon_escape_yaw").as_double());
    const double lat_dist_p = pass_left ? cb_x : -cb_x;
    const bool headon_threat = v46_headon_yaw > 0.0 && cb_y <= 54.0 && lat_dist_p < 13.5;
    const double eff_min_gap = headon_threat ?
      6.0 : std::max(4.0, this->get_parameter("ring23_pursuit_min_gap_cm").as_double());
    // V3h：间隙太窄说明这一侧其实过不去；V4：精确通道中点 + 外侧黑线安全余量 + 近锥提前量；
    // V4.6-Lite：仅正前方 54 cm 内近锥且横向净空 <13.5 cm 时，按外侧黑线余量软限幅补足防死区底舵。
    if (!laterally_clear && gap_cm >= eff_min_gap) {
      double offset_from_cone = 6.75 + 0.5 * gap_cm;
      if (this->get_parameter("v4_pursuit_mid_enable").as_bool()) {
        const double frac = this->get_parameter("v4_pursuit_gap_frac").as_double();
        const double outer_m = this->get_parameter("v4_pursuit_outer_margin_cm").as_double();
        const double min_c_off = this->get_parameter("v4_pursuit_min_cone_off_cm").as_double();
        const double safe_outer = 6.75 + std::max(0.0, gap_cm - outer_m);
        offset_from_cone = 6.75 + frac * gap_cm;
        if (safe_outer >= min_c_off) {
          offset_from_cone = clamp(offset_from_cone, min_c_off, safe_outer);
        } else {
          offset_from_cone = std::max(
            offset_from_cone, std::min(min_c_off, 6.75 + std::max(0.0, gap_cm - 8.2)));
        }
      }
      if (pursuit_cap_offset > 0.0) {
        offset_from_cone = std::min(offset_from_cone, pursuit_cap_offset);
      }
      const double target_x = cb_x + (pass_left ? -offset_from_cone : offset_from_cone);
      const double y_lead = this->get_parameter("v4_pursuit_y_lead_cm").as_double();
      const double target_y = std::max(12.0, cb_y - y_lead);
      const double l2 = target_x * target_x + target_y * target_y;
      if (l2 > 100.0) {
        const double kappa_max = std::max(
          0.2, this->get_parameter("ring23_pursuit_kappa_max").as_double());
        const double kappa = std::clamp(200.0 * target_x / l2, -kappa_max, kappa_max);
        linear_speed = std::min(
          linear_speed,
          std::max(0.05, this->get_parameter("ring23_pursuit_speed").as_double()));
        double pursuit_yaw = -linear_speed * kappa;
        if (headon_threat) {
          const double outer_ed = result_opt ?
            (pass_left ? result_opt->near_left_cm : result_opt->near_right_cm) : -1.0;
          const double ed_scale = outer_ed < 0.0 ? 1.0 : clamp((outer_ed - 10.5) / 3.0, 0.0, 1.0);
          const double urg_y = clamp((54.0 - cb_y) / 16.0, 0.0, 1.0);
          const double urg_x = clamp((13.5 - lat_dist_p) / 10.0, 0.0, 1.0);
          const double esc_floor = v46_headon_yaw * (0.45 + 0.55 * std::max(urg_y, urg_x)) * ed_scale;
          if (pass_left) {
            pursuit_yaw = std::max(pursuit_yaw, esc_floor);
          } else {
            pursuit_yaw = std::min(pursuit_yaw, -esc_floor);
          }
        }
        const double lane_yaw = yaw_rate;
        const bool same_dir = (pursuit_yaw >= 0.0) == (lane_yaw >= 0.0);
        const bool allow_lane_boost =
          this->get_parameter("v4_pursuit_safe_merge").as_bool() ? lane_turns_away : true;
        const double merged_yaw =
          (allow_lane_boost && same_dir && std::abs(lane_yaw) > std::abs(pursuit_yaw)) ?
          lane_yaw : pursuit_yaw;
        yaw_rate = std::clamp(merged_yaw, -max_yaw_rate_, max_yaw_rate_);
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 200,
          "[ring23-pursuit] side=%s gap=%.1f target=(%.1f,%.1f) kappa=%.2f pursue=%+.2f lane=%+.2f -> yaw=%+.2f v=%.2f",
          pass_left ? "L" : "R", gap_cm, target_x, target_y, kappa,
          pursuit_yaw, lane_yaw, yaw_rate, linear_speed);
      }
    }
  }

  // V4 + V5.0 + V5.3：近带物理厘米级黑线主动排斥守卫
  // （Bonus 视觉制导期间放宽边距，且防止深色数字圆盘在白路内部被误判成黑线边界把车推回两数字中间）
  if (this->get_parameter("v4_edge_guard_enable").as_bool() &&
      !yellow_stop_now && !publish_stop_cmd &&
      result_opt && result_opt->line_detected && !g_red_avoid.is_red_line)
  {
    const bool bonus_active_eg =
      this->get_parameter("v5_bonus_commit_enable").as_bool() && std::abs(lane_bias_) > 1e-3;
    double e_margin = this->get_parameter("v4_edge_guard_margin_cm").as_double();
    if (bonus_active_eg) {
      e_margin = std::min(e_margin, this->get_parameter("v5_bonus_edge_guard_cm").as_double());
    }
    const double bonus_raw_min = bonus_active_eg ?
      clamp(this->get_parameter("v53_bonus_edge_raw_err_min").as_double(), 0.0, 0.60) : 0.0;
    const double e_gain = this->get_parameter("v4_edge_guard_gain").as_double();
    const double e_max_push = this->get_parameter("v4_edge_guard_max_yaw").as_double();
    const double e_slow_spd = std::max(
      0.08, this->get_parameter("v5_edge_guard_slow_speed").as_double());
    const double nl_cm = result_opt->near_left_cm;
    const double nr_cm = result_opt->near_right_cm;
    const bool has_cb_eg = cone_seen_now && curve_pass.side != 0 &&
      curve_pass.cone_base.has_value() && (tick - curve_pass.gap_tick <= 0.25);
    const bool allow_left_guard =
      !(bonus_active_eg && lane_bias_ < 0.0 && result_opt->raw_error < bonus_raw_min);
    const bool allow_right_guard =
      !(bonus_active_eg && lane_bias_ > 0.0 && result_opt->raw_error > -bonus_raw_min);
    if (allow_left_guard && nl_cm >= 0.0 && nl_cm < e_margin && (nr_cm < 0.0 || nr_cm > e_margin + 1.5)) {
      const bool cone_blocks_right = has_cb_eg && curve_pass.cone_base->y <= 55.0 &&
        curve_pass.cone_base->x >= -3.0 && curve_pass.cone_base->x <= 16.5;
      if (!cone_blocks_right) {
        const double push = clamp(e_gain * (e_margin - nl_cm), 0.0, e_max_push);
        yaw_rate = clamp(yaw_rate - push, -max_yaw_rate_, max_yaw_rate_);
        if (nl_cm < 12.5) {
          linear_speed = std::min(linear_speed, e_slow_spd);
        }
      }
    } else if (allow_right_guard && nr_cm >= 0.0 && nr_cm < e_margin && (nl_cm < 0.0 || nl_cm > e_margin + 1.5)) {
      const bool cone_blocks_left = has_cb_eg && curve_pass.cone_base->y <= 55.0 &&
        curve_pass.cone_base->x >= -16.5 && curve_pass.cone_base->x <= 3.0;
      if (!cone_blocks_left) {
        const double push = clamp(e_gain * (e_margin - nr_cm), 0.0, e_max_push);
        yaw_rate = clamp(yaw_rate + push, -max_yaw_rate_, max_yaw_rate_);
        if (nr_cm < 12.5) {
          linear_speed = std::min(linear_speed, e_slow_spd);
        }
      }
    }
  }

  // V4.6-Lite：可选的 38 cm 摄像头下沿盲区防急回舵（YAML 默认 0.0 关闭；现场改 0.22 即可生效）
  const double v46_dt = g_v46_last_step_tick > -1e8 ?
    clamp(tick - g_v46_last_step_tick, 0.0, 0.15) : 0.033;
  g_v46_last_step_tick = tick;
  const double v46_blind_m = std::max(
    0.0, this->get_parameter("v46_blind_hold_m").as_double());
  if (v46_blind_m > 0.0 && !yellow_stop_now && !publish_stop_cmd &&
      !cone_seen_now && g_v46_last_close_cone_side != 0 &&
      g_v46_blind_dist_m < v46_blind_m &&
      (tick - g_v46_last_close_cone_tick) <= 6.0)
  {
    const bool v46_odom_fresh = odom_valid_ && (this->now() - odom_stamp_).seconds() <= 0.5;
    const double v_adv = v46_odom_fresh ?
      std::abs(odom_forward_) : (g_motion.valid ? std::max(0.0, g_motion.last_linear) : 0.0);
    g_v46_blind_dist_m += std::max(v_adv, std::max(0.0, linear_speed) * 0.6) * v46_dt;
    const double p1_m = 0.55 * v46_blind_m;
    double cn_back_lim = 0.05;
    if (g_v46_blind_dist_m > p1_m) {
      const double alpha_p2 = clamp(
        (g_v46_blind_dist_m - p1_m) / std::max(0.05, v46_blind_m - p1_m), 0.0, 1.0);
      cn_back_lim = 0.05 + 0.45 * alpha_p2;
    }
    const double nl_b = result_opt ? result_opt->near_left_cm : -1.0;
    const double nr_b = result_opt ? result_opt->near_right_cm : -1.0;
    const double ne_b = (result_opt && result_opt->near_valid) ? result_opt->near_error : 0.0;
    const double oob_ed_cm = this->get_parameter("v46_blind_oob_edge_cm").as_double();
    const double oob_ne_th = this->get_parameter("v46_blind_oob_ne").as_double();
    const double oob_cap_w = this->get_parameter("v46_blind_oob_back_yaw").as_double();
    if (g_v46_last_close_cone_side < 0) {
      const bool oob_risk = (nr_b >= 0.0 && nr_b < oob_ed_cm) || (ne_b <= -oob_ne_th);
      if (oob_risk) {
        cn_back_lim = std::max(cn_back_lim, oob_cap_w);
      }
      yaw_rate = std::min(yaw_rate, cn_back_lim);
    } else {
      const bool oob_risk = (nl_b >= 0.0 && nl_b < oob_ed_cm) || (ne_b >= oob_ne_th);
      if (oob_risk) {
        cn_back_lim = std::max(cn_back_lim, oob_cap_w);
      }
      yaw_rate = std::max(yaw_rate, -cn_back_lim);
    }
    linear_speed = std::min(linear_speed, 0.14);
  }

  // V4：红色禁停区离开相机底部后，限制向红区回正角速度防止后轮扫过 +30s 红区
  const double v4_rl_hold = this->get_parameter("v4_red_line_rear_hold_sec").as_double();
  if (!yellow_stop_now && !g_red_avoid.is_red_line && v4_rl_hold > 0.0 &&
      (tick - g_v4_last_rl_tick) <= v4_rl_hold)
  {
    double back_lim = this->get_parameter("v4_red_line_rear_back_yaw").as_double();
    if (this->get_parameter("v4_rl_edge_safe_enable").as_bool() && result_opt) {
      const double nl_rl = result_opt->near_left_cm;
      const double nr_rl = result_opt->near_right_cm;
      const bool v52_rl_guard =
        this->get_parameter("v52_rl_opp_guard_enable").as_bool();
      const double rl_safe_cm = v52_rl_guard ?
        std::max(13.5, this->get_parameter("v4_rl_edge_safe_cm").as_double()) :
        this->get_parameter("v4_rl_edge_safe_cm").as_double();
      const double opp_ne = g_v4_last_rl_on_left ?
        -result_opt->near_error : result_opt->near_error;
      if (g_v4_last_rl_on_left) {
        if (v52_rl_guard && nr_rl < 0.0 && opp_ne >= 0.20) {
          back_lim = max_yaw_rate_;
        } else if (nr_rl >= 0.0 && nr_rl < rl_safe_cm) {
          back_lim = std::max(
            back_lim, clamp(back_lim + 0.28 * (rl_safe_cm - nr_rl), 0.0, max_yaw_rate_));
        }
      } else {
        if (v52_rl_guard && nl_rl < 0.0 && opp_ne >= 0.20) {
          back_lim = max_yaw_rate_;
        } else if (nl_rl >= 0.0 && nl_rl < rl_safe_cm) {
          back_lim = std::max(
            back_lim, clamp(back_lim + 0.28 * (rl_safe_cm - nl_rl), 0.0, max_yaw_rate_));
        }
      }
    }
    if (g_v4_last_rl_on_left) {
      yaw_rate = std::min(yaw_rate, back_lim);
    } else {
      yaw_rate = std::max(yaw_rate, -back_lim);
    }
    linear_speed = std::min(
      linear_speed, std::max(0.08, this->get_parameter("v5_rl_hold_speed").as_double()));
  }

  // V4 + V4.11：发卡急弯分级限速（居中无锥无险走 v47_safe_hairpin_speed；贴黑线/极大近偏/见锥立即锁回 v4_hairpin_speed）
  const double v4_hp_spd = this->get_parameter("v4_hairpin_speed").as_double();
  if (!yellow_stop_now && v4_hp_spd > 0.0 && result_opt && result_opt->line_detected &&
      (std::abs(result_opt->far_error) >= 0.45 || std::abs(result_opt->near_error) >= 0.40))
  {
    const double v47_safe_hp = this->get_parameter("v47_safe_hairpin_speed").as_double();
    if (v47_safe_hp > v4_hp_spd) {
      const double nl_hp = result_opt->near_left_cm;
      const double nr_hp = result_opt->near_right_cm;
      const bool tight_hp =
        std::abs(result_opt->near_error) >= 0.44 ||
        (nl_hp >= 0.0 && nl_hp < 13.5) ||
        (nr_hp >= 0.0 && nr_hp < 13.5) ||
        (this->get_parameter("v411_cone_tight_hairpin").as_bool() &&
         cone_seen_now && g_red_avoid.bottom_ratio >= 0.35);
      linear_speed = std::min(linear_speed, tight_hp ? v4_hp_spd : v47_safe_hp);
    } else {
      linear_speed = std::min(linear_speed, v4_hp_spd);
    }
  }

  // V5.0：顶带远瞻入弯预减速（直道 0.60 m/s 提前 1m 看到 90° 弯先平稳压至 0.34 m/s，防高速外甩）
  const double v47_top_spd = this->get_parameter("v47_top_entry_preslow_speed").as_double();
  if (!yellow_stop_now && v47_top_spd > 0.0 && result_opt &&
      result_opt->top_valid && std::abs(result_opt->top_error) >= 0.36)
  {
    linear_speed = std::min(linear_speed, v47_top_spd);
  }

  // V4.11 + V5.0：黄线远距预减速（门槛可配，避免 1.2m 外过早爬行，仍保证稳刹不压黄线）
  const double v47_yel_spd = this->get_parameter("v47_yellow_preslow_speed").as_double();
  const double v5_yel_min_br = clamp(
    this->get_parameter("v5_yellow_preslow_min_bottom").as_double(), 0.05, 0.65);
  if (!yellow_stop_now && v47_yel_spd > 0.0 && result_opt &&
      result_opt->yellow_bottom_ratio >= v5_yel_min_br &&
      !result_opt->yellow_line_detected && !yellow_line_latched_)
  {
    linear_speed = std::min(linear_speed, v47_yel_spd);
  }

  // V5.0 + V5.3：大数字视觉制导变道期温和限速（保留充足阿克曼横向变道裕度，确保完全压大不碰小）
  const double v5_homing_spd = this->get_parameter("v5_bonus_homing_speed").as_double();
  const double v5_homing_lb_th = g_v5_bonus_commit_enable ? 0.14 : 0.25;
  if (!yellow_stop_now && !publish_stop_cmd && v5_homing_spd > 0.0 &&
      std::abs(lane_bias_) >= v5_homing_lb_th)
  {
    linear_speed = std::min(linear_speed, v5_homing_spd);
  }

  // V4.12：按当前转弯弧段累计转角，由蓝 V 双分支确认切线出口。
  const bool v412_odom_fresh = odom_valid_ && std::isfinite(odom_yaw_) &&
    (this->now() - odom_stamp_).seconds() <= 0.5;
  if (yellow_stop_now) {
    g_v412_exit_until = -1e9;
  }
  if (yellow_stop_now || !v412_odom_fresh) {
    g_v412_rb_yaw = {};
  } else {
    g_v412_rb_yaw.observe(odom_yaw_, v46_dt);
  }
  const double rb_exit_angle = g_v412_rb_yaw.exit_angle();

  const bool v412_in_lane =
    !yellow_stop_now && !publish_stop_cmd &&
    result_opt && result_opt->line_detected &&
    !guard_active && !curve_pass.blocked && curve_pass.side == 0 &&
    !g_red_avoid.is_red_line && !(soft_red_active && g_red_avoid.risk > 0.05) &&
    g_corner.phase == CornerPhase::IDLE;
  bool v412_rb_exit_active = false;
  if (this->get_parameter("v412_rb_exit_enable").as_bool() &&
      !yellow_stop_now && !publish_stop_cmd && result_opt)
  {
    const double min_deg = this->get_parameter("v412_rb_exit_min_yaw_deg").as_double();
    const bool v412_has_lane_bias =
      std::abs(lane_bias_) > 1e-3 &&
      (this->now() - lane_bias_stamp_).seconds() <= lane_bias_timeout_;
    if (tick >= g_v412_exit_cooldown_until &&
        tick >= g_v412_exit_until &&
        !v412_has_lane_bias &&
        std::abs(rb_exit_angle) >= min_deg &&
        result_opt->near_fill >= 0.92 &&
        result_opt->far_fill >= 0.85 &&
        result_opt->top_center_white < 0.20 &&
        result_opt->top_left_white >= 0.25 &&
        result_opt->top_right_white >= 0.25)
    {
      const double exit_sec = std::max(0.05, this->get_parameter("v412_rb_exit_sec").as_double());
      g_v412_exit_sign = rb_exit_angle > 0.0 ? -1.0 : 1.0;
      g_v412_exit_until = tick + exit_sec;
      g_v412_exit_cooldown_until = tick + 2.5;
      RCLCPP_INFO(
        get_logger(),
        "[v412-rb-exit] Y-fork detected! cum_yaw=%+.1fdeg tc=%.2f tl=%.2f tr=%.2f -> exit %s %.2fs",
        rb_exit_angle, result_opt->top_center_white,
        result_opt->top_left_white, result_opt->top_right_white,
        g_v412_exit_sign < 0.0 ? "RIGHT" : "LEFT", exit_sec);
    }
    if (tick < g_v412_exit_until) {
      const bool acquired =
        result_opt->near_fill < 0.85 &&
        result_opt->far_valid &&
        ((g_v412_exit_sign < 0.0 && result_opt->far_error >= 0.12) ||
         (g_v412_exit_sign > 0.0 && result_opt->far_error <= -0.12));
      if (acquired) {
        g_v412_exit_until = -1e9;
        g_v412_rb_yaw = {};
      } else if (v412_in_lane) {
        const double exit_bias_yaw = std::max(
          0.0, this->get_parameter("v412_rb_exit_yaw").as_double());
        const double nl_ex = result_opt->near_left_cm;
        const double nr_ex = result_opt->near_right_cm;
        const bool edge_ok =
          (g_v412_exit_sign < 0.0 && (nr_ex < 0.0 || nr_ex >= 13.5)) ||
          (g_v412_exit_sign > 0.0 && (nl_ex < 0.0 || nl_ex >= 13.5));
        if (edge_ok) {
          if (g_v412_exit_sign < 0.0) {
            yaw_rate = std::min(yaw_rate, -exit_bias_yaw);
          } else {
            yaw_rate = std::max(yaw_rate, exit_bias_yaw);
          }
          linear_speed = std::min(
            linear_speed,
            std::max(0.08, this->get_parameter("v412_rb_exit_speed").as_double()));
          v412_rb_exit_active = true;
        }
      }
    }
  }

  // V4.12：常规巡线可选转向平滑变化率限制（YAML 默认 0.0 关闭，现场需要更柔和入弯可改 4.0~6.0）
  const double v412_slew = std::max(0.0, this->get_parameter("v412_yaw_slew_rate").as_double());
  if (v412_slew > 0.0 && v412_in_lane && !v412_rb_exit_active && v46_dt > 1e-4) {
    const double max_dw = v412_slew * v46_dt;
    yaw_rate = clamp(yaw_rate, g_v412_prev_yaw - max_dw, g_v412_prev_yaw + max_dw);
  }
  g_v412_prev_yaw = (yellow_stop_now || publish_stop_cmd) ? 0.0 : yaw_rate;

  // 记录最近一次正常运动命令，供短暂丢线时继续低速前进。
  if (!yellow_stop_now && linear_speed > 0.0) {
    g_motion.valid = true;
    g_motion.last_linear = linear_speed;
    g_motion.last_yaw = yaw_rate;
  }

  // 红色检测和风险计算已经完成后再发布调试图，
  // 避免上一版调试红点总是落后一帧。
  if (result_opt && debug_enabled_) {
    publish_debug_image(msg, frame_bgr, *result_opt);
  }

  publish_cmd_vel(linear_speed, yaw_rate, publish_stop_cmd);

  if (current_state != last_state_ ||
      current_state == TrackState::LOST ||
      current_state == TrackState::YELLOW_LINE_DETECTED)
  {
    publish_state(current_state);
  }

  last_state_ = current_state;
}

std::optional<ProcessingResult> LineFollowerNode::process_image(
  const cv::Mat & frame_bgr) const
{
  if (frame_bgr.empty()) {
    return std::nullopt;
  }

  const int height = frame_bgr.rows;
  const int width = frame_bgr.cols;

  // ============================================================
  // 1. ROI
  // ============================================================
  const int roi_top = std::clamp(
    static_cast<int>(height * (1.0 - roi_top_ratio_)),
    0,
    height - 1);

  const int roi_bottom = std::clamp(
    height - static_cast<int>(height * roi_bottom_ratio_),
    roi_top + 1,
    height);

  const int roi_height = roi_bottom - roi_top;

  const cv::Rect roi_rect(0, roi_top, width, roi_height);
  const cv::Mat roi = frame_bgr(roi_rect);

  // ============================================================
  // 2. 高斯滤波 + HSV
  // ============================================================
  cv::Mat blurred;
  cv::GaussianBlur(
    roi,
    blurred,
    cv::Size(gaussian_kernel_, gaussian_kernel_),
    0);

  cv::Mat hsv;
  cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

  // ============================================================
  // 3. 黄色线独立检测
  // ============================================================
  bool yellow_line_detected = false;
  double yellow_bottom_ratio = 0.0;
  cv::Mat yellow_mask;

  if (use_yellow_filter_) {
    const cv::Scalar lower_yellow(
      static_cast<double>(yellow_h_low_),
      static_cast<double>(yellow_s_min_),
      static_cast<double>(yellow_v_min_));

    const cv::Scalar upper_yellow(
      static_cast<double>(yellow_h_high_),
      255.0,
      255.0);

    cv::inRange(hsv, lower_yellow, upper_yellow, yellow_mask);

    const int yellow_pixels = cv::countNonZero(yellow_mask);
    const double yellow_area_ratio =
      yellow_mask.total() > 0 ?
      static_cast<double>(yellow_pixels) /
        static_cast<double>(yellow_mask.total()) :
      0.0;

    bool yellow_near_ok = true;
    const double preslow_th = std::min(g_v48_yellow_preslow_ratio, yellow_area_ratio_threshold_);
    if (yellow_area_ratio >= preslow_th) {
      int bottom_y = -1;
      for (int y = yellow_mask.rows - 1; y >= 0; --y) {
        if (cv::countNonZero(yellow_mask.row(y)) > 0) {
          bottom_y = y;
          break;
        }
      }
      yellow_bottom_ratio = bottom_y >= 0 ?
        static_cast<double>(bottom_y + 1) / static_cast<double>(std::max(1, yellow_mask.rows)) :
        0.0;
      if (g_yellow_min_bottom_ratio > 0.0) {
        yellow_near_ok = yellow_bottom_ratio >= g_yellow_min_bottom_ratio;
      }
    }

    yellow_line_detected =
      yellow_area_ratio >= yellow_area_ratio_threshold_ && yellow_near_ok;
  }

  // ============================================================
  // 4. 白色道路 mask
  //
  // use_white_filter=true 时只使用 HSV 白色 mask，
  // 不再和灰度 threshold 做 OR，减少环境高亮/反光污染。
  // ============================================================
  cv::Mat binary;

  if (use_white_filter_) {
    const cv::Scalar lower_white(
      static_cast<double>(white_h_low_),
      0.0,
      static_cast<double>(white_v_min_));

    const cv::Scalar upper_white(
      static_cast<double>(white_h_high_),
      static_cast<double>(white_s_max_),
      255.0);

    cv::inRange(hsv, lower_white, upper_white, binary);
  } else {
    cv::Mat gray;
    cv::cvtColor(blurred, gray, cv::COLOR_BGR2GRAY);

    const int threshold_type =
      invert_binary_ ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;

    cv::threshold(
      gray,
      binary,
      binary_threshold_,
      255,
      threshold_type);
  }

  // V3h9：将黄色停车线桥接进可行白路掩膜，防止连通域筛选把黄线前方的道路整片切断。
  if (g_yellow_bridge_white_mask && !yellow_mask.empty()) {
    cv::bitwise_or(binary, yellow_mask, binary);
  }

  // ============================================================
  // 5. 形态学：先去小噪声，再补小断裂
  // ============================================================
  cv::morphologyEx(
    binary,
    binary,
    cv::MORPH_OPEN,
    morph_element_,
    cv::Point(-1, -1),
    1);

  cv::morphologyEx(
    binary,
    binary,
    cv::MORPH_CLOSE,
    morph_element_,
    cv::Point(-1, -1),
    morph_iterations_);

  // ============================================================
  // V3f：只保留与车前方连通的白路。这一步之后，binary_mask、
  // 质心、近/远带、锥间隙全都只看这一块，墙和赛道外地面自动出局。
  // 关掉（white_seed_connected: false）即退回 V3e 的行为。
  // ============================================================
  if (g_white_seed_connected) {
    keep_vehicle_component(binary, binary.cols / 2, binary.rows - 1);
  }

  // V3h15：在局部前视寻道掩膜 nav_binary 中直接扣掉外扩红锥与红禁停区，
  // 保留原始 result.binary_mask 供锥间隙量宽使用；环岛出口遇锥时前视红点会自动跳进最宽自由白道。
  cv::Mat nav_binary = binary;
  bool red_carved = false;
  if (g_v3h15_mask_red_in_white && enable_red_filter_) {
    nav_binary = binary.clone();
    cv::Mat r_m1, r_m2, r_mask;
    cv::inRange(
      hsv,
      cv::Scalar(red_h_low_1_, red_s_min_, red_v_min_),
      cv::Scalar(red_h_high_1_, 255, 255),
      r_m1);
    cv::inRange(
      hsv,
      cv::Scalar(red_h_low_2_, red_s_min_, red_v_min_),
      cv::Scalar(red_h_high_2_, 255, 255),
      r_m2);
    cv::bitwise_or(r_m1, r_m2, r_mask);
    const cv::Mat rk = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(r_mask, r_mask, cv::MORPH_OPEN, rk, cv::Point(-1, -1), 1);
    cv::morphologyEx(r_mask, r_mask, cv::MORPH_CLOSE, rk, cv::Point(-1, -1), 2);
    std::vector<std::vector<cv::Point>> rcnts;
    cv::findContours(r_mask, rcnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double r_area_tot = std::max(1.0, static_cast<double>(r_mask.total()));
    const double c_area_min = std::max(
      0.0, this->get_parameter("red_cone_area_ratio_threshold").as_double());
    const int c_min_w = std::max(
      1, static_cast<int>(this->get_parameter("red_cone_min_bbox_width").as_int()));
    const int c_min_h = std::max(
      1, static_cast<int>(this->get_parameter("red_cone_min_bbox_height").as_int()));
    const double l_ar_min = std::max(
      1.0, this->get_parameter("red_line_aspect_ratio_min").as_double());
    const double l_w_min = clamp(
      this->get_parameter("red_line_min_width_ratio").as_double(), 0.05, 1.0);
    const int rz_pad = std::max(0, cvRound(g_v3h15_rz_pad_px));
    for (const auto & rc : rcnts) {
      const double ra = cv::contourArea(rc);
      if (ra <= 0.0) {
        continue;
      }
      const cv::Rect rb = cv::boundingRect(rc);
      if (rb.width <= 0 || rb.height <= 0) {
        continue;
      }
      const double rar = static_cast<double>(rb.width) / static_cast<double>(rb.height);
      const bool looks_l =
        rar >= l_ar_min && static_cast<double>(rb.width) >= static_cast<double>(width) * l_w_min;
      const cv::Size2f rot = cv::minAreaRect(rc).size;
      const double rlen = std::max(rot.width, rot.height);
      const double rthk = std::min(rot.width, rot.height);
      const bool thin_s =
        rlen >= 24.0 && rthk > 0.0 && rthk <= 0.08 * width &&
        rlen >= 4.0 * rthk && rb.width >= 0.40 * rb.height;
      const double r_br =
        static_cast<double>(rb.br().y) / std::max(1.0, static_cast<double>(roi_height));
      if (looks_l || thin_s) {
        if (r_br >= 0.22) {
          const int y1 = std::max(0, rb.y - 10);
          const int y2 = std::min(roi_height, rb.br().y + 20);
          if (rb.x + 0.5 * rb.width < 0.5 * width) {
            const int x2 = std::min(width, rb.br().x + rz_pad);
            if (x2 > 0 && y2 > y1) {
              nav_binary(cv::Rect(0, y1, x2, y2 - y1)).setTo(0);
              red_carved = true;
            }
          } else {
            const int x1 = std::max(0, rb.x - rz_pad);
            if (width > x1 && y2 > y1) {
              nav_binary(cv::Rect(x1, y1, width - x1, y2 - y1)).setTo(0);
              red_carved = true;
            }
          }
        }
      } else if (rb.width >= c_min_w && rb.height >= c_min_h &&
                 (ra / r_area_tot) >= c_area_min &&
                 r_br >= g_v3h15_cone_min_bottom && r_br <= g_v3h16_cone_max_bottom)
      {
        const int pad = std::max(0, cvRound(g_v3h15_cone_pad_px * (0.75 + 0.50 * r_br)));
        const int x1 = std::max(0, rb.x - pad);
        const int x2 = std::min(width, rb.br().x + pad);
        const int y1 = std::max(0, rb.y - 8);
        const int y2 = std::min(roi_height, rb.br().y + 18);
        if (x2 > x1 && y2 > y1) {
          nav_binary(cv::Rect(x1, y1, x2 - x1, y2 - y1)).setTo(0);
          red_carved = true;
        }
      }
    }
  }

  ProcessingResult result{};
  result.line_detected = false;
  result.yellow_line_detected = yellow_line_detected;
  result.yellow_bottom_ratio = yellow_bottom_ratio;
  result.roi_bgr = roi.clone();
  result.binary_mask = binary.clone();
  result.roi_top = roi_rect.y;
  result.roi_bottom = roi_rect.y + roi_rect.height;

  // ============================================================
  // 6. 最大轮廓只做存在性判断 / fallback / debug
  // ============================================================
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(
    binary,
    contours,
    cv::RETR_EXTERNAL,
    cv::CHAIN_APPROX_SIMPLE);

  bool contour_valid = false;
  cv::Point2f contour_centroid(
    static_cast<float>(width) * 0.5F,
    static_cast<float>(roi_height) * 0.70F);

  if (!contours.empty()) {
    double max_area = 0.0;
    size_t best_index = 0;

    for (size_t i = 0; i < contours.size(); ++i) {
      const double area = cv::contourArea(contours[i]);
      if (area > max_area) {
        max_area = area;
        best_index = i;
      }
    }

    if (max_area >= min_contour_area_) {
      contour_valid = true;
      result.bounding_box = cv::boundingRect(contours[best_index]);

      const auto moments = cv::moments(contours[best_index]);
      if (moments.m00 != 0.0) {
        contour_centroid.x =
          static_cast<float>(moments.m10 / moments.m00);
        contour_centroid.y =
          static_cast<float>(moments.m01 / moments.m00);
      } else {
        contour_centroid.x =
          static_cast<float>(
            result.bounding_box.x + result.bounding_box.width / 2.0);
        contour_centroid.y =
          static_cast<float>(
            result.bounding_box.y + result.bounding_box.height / 2.0);
      }
    }
  }

  // ============================================================
  // 7. 局部前视白色通道中心
  //
  // 不再用“整块白色区域面积质心”直接控制。
  // 在局部横向带中找连续白色通道，并选择最接近参考位置的通道。
  // ============================================================
  auto find_band_center =
    [&](int y0, int y1, double reference_x, double & fill_ratio,
      double & width_ratio) -> std::optional<double>
    {
      fill_ratio = 0.0;
      width_ratio = 0.0;
      y0 = std::clamp(y0, 0, binary.rows - 1);
      y1 = std::clamp(y1, y0 + 1, binary.rows);

      const cv::Mat band =
        nav_binary(cv::Rect(0, y0, nav_binary.cols, y1 - y0));

      const int band_height = band.rows;
      if (band_height <= 0) {
        return std::nullopt;
      }

      // 一列中至少 30% 像素是白色，才认为属于道路。
      constexpr double kColumnWhiteRatio = 0.30;
      const int min_white_pixels = std::max(
        1,
        static_cast<int>(
          static_cast<double>(band_height) * kColumnWhiteRatio));

      std::vector<unsigned char> active(binary.cols, 0);

      for (int x = 0; x < binary.cols; ++x) {
        if (cv::countNonZero(band.col(x)) >= min_white_pixels) {
          active[x] = 1;
        }
      }

      // fill_ratio = 有效白列占整幅宽度的比例。
      // 窄路有边界，通常 0.4~0.9；路口/路尽头整条都是白的，接近 1.0。
      if (binary.cols > 0) {
        int active_count = 0;
        for (int x = 0; x < binary.cols; ++x) {
          active_count += active[x] ? 1 : 0;
        }
        fill_ratio =
          static_cast<double>(active_count) / static_cast<double>(binary.cols);
      }

      // 太窄的连续白色区域视为反光/噪声；V3h16 扣区时用 55 px 门槛过滤细缝，但保持贴近 reference_x 的选道防跨岔跳变。
      const int min_run_w = (red_carved && g_v3h16_keep_ref_selection) ? 55 : 20;

      bool found = false;
      double best_center = reference_x;
      double best_distance = 1e9;
      int best_width = 0;

      auto scan_runs = [&](int min_w, bool prefer_widest) {
        int run_start = -1;
        for (int x = 0; x <= binary.cols; ++x) {
          const bool is_active =
            (x < binary.cols) ? (active[x] != 0) : false;

          if (is_active && run_start < 0) {
            run_start = x;
          }

          if ((!is_active || x == binary.cols) && run_start >= 0) {
            const int run_end = x - 1;
            const int run_width = run_end - run_start + 1;

            if (run_width >= min_w) {
              const double center =
                0.5 * static_cast<double>(run_start + run_end);

              double distance;
              if (reference_x >= static_cast<double>(run_start) &&
                  reference_x <= static_cast<double>(run_end))
              {
                distance = 0.0;
              } else {
                distance = std::abs(center - reference_x);
              }

              if (prefer_widest) {
                if (!found ||
                    run_width > best_width ||
                    (run_width == best_width && distance < best_distance))
                {
                  found = true;
                  best_center = center;
                  best_distance = distance;
                  best_width = run_width;
                }
              } else if (!found ||
                         distance < best_distance ||
                         (std::abs(distance - best_distance) < 1e-6 &&
                          run_width > best_width))
              {
                found = true;
                best_center = center;
                best_distance = distance;
                best_width = run_width;
              }
            }

            run_start = -1;
          }
        }
      };

      scan_runs(min_run_w, red_carved && !g_v3h16_keep_ref_selection);
      if (!found && min_run_w > 20) {
        scan_runs(20, true);
      }

      if (!found) {
        return std::nullopt;
      }

      if (binary.cols > 0) {
        width_ratio =
          static_cast<double>(best_width) / static_cast<double>(binary.cols);
      }

      return best_center;
    };

  // ============================================================
  // 8. 双采样带
  // near：当前车前道路，权重大
  // far ：提前感知弯道方向
  // ============================================================
  const int far_y0 = static_cast<int>(static_cast<double>(roi_height) * 0.34);
  const int far_y1 = static_cast<int>(static_cast<double>(roi_height) * 0.56);
  const int near_y0 = static_cast<int>(static_cast<double>(roi_height) * 0.62);
  const int near_y1 = static_cast<int>(static_cast<double>(roi_height) * 0.88);

  const double image_center_x = static_cast<double>(width) * 0.5;

  double near_fill = 0.0;
  double near_width_ratio = 0.0;
  double far_fill = 0.0;
  double far_width_ratio = 0.0;

  const auto near_center =
    find_band_center(near_y0, near_y1, image_center_x, near_fill, near_width_ratio);

  const double far_reference =
    near_center.has_value() ? near_center.value() : image_center_x;

  const auto far_center =
    find_band_center(far_y0, far_y1, far_reference, far_fill, far_width_ratio);

  // V5.0：顶带远瞻中心（ROI 8%~28%，供 0.60 m/s 高速入 90° 急弯提前预减速）
  const int top_y0 = static_cast<int>(roi_height * 0.08);
  const int top_y1 = static_cast<int>(roi_height * 0.28);
  double top_band_fill = 0.0;
  double top_band_width_ratio = 0.0;
  const double top_reference = far_center.has_value() ? far_center.value() : far_reference;
  const auto top_center =
    find_band_center(top_y0, top_y1, top_reference, top_band_fill, top_band_width_ratio);
  result.top_valid = top_center.has_value();
  result.top_error = result.top_valid ?
    clamp((top_center.value() - image_center_x) / image_center_x, -1.0, 1.0) : 0.0;

  // ROI 最上面 25% 的白色占比：正前方还有没有白路。
  // 路尽头/路口时这里会掉到 0.0~0.15。
  double top_white_ratio = 0.0;
  {
    const int top_h = std::max(1, static_cast<int>(static_cast<double>(roi_height) * 0.25));
    const cv::Rect top_rect(0, 0, binary.cols, std::min(top_h, binary.rows));
    const cv::Mat top_band = binary(top_rect);
    if (top_band.total() > 0) {
      top_white_ratio =
        static_cast<double>(cv::countNonZero(top_band)) /
        static_cast<double>(top_band.total());
    }
  }
  // V4.12：蓝V双分支Y口检测三区白占比（中上缺白 + 左上/右上双分支同时有白路）
  double top_center_white = 1.0;
  double top_left_white = 0.0;
  double top_right_white = 0.0;
  if (binary.rows > 4 && binary.cols > 8) {
    const int tc_h = std::max(1, static_cast<int>(static_cast<double>(roi_height) * 0.22));
    const int tc_x0 = std::clamp(static_cast<int>(static_cast<double>(binary.cols) * 0.33), 0, binary.cols - 1);
    const int tc_x1 = std::clamp(static_cast<int>(static_cast<double>(binary.cols) * 0.67), tc_x0 + 1, binary.cols);
    const cv::Mat tc_band = binary(cv::Rect(tc_x0, 0, tc_x1 - tc_x0, std::min(tc_h, binary.rows)));
    if (tc_band.total() > 0) {
      top_center_white = static_cast<double>(cv::countNonZero(tc_band)) / static_cast<double>(tc_band.total());
    }
    const int side_y0 = std::clamp(static_cast<int>(static_cast<double>(roi_height) * 0.15), 0, std::max(0, binary.rows - 1));
    const int side_y1 = std::clamp(static_cast<int>(static_cast<double>(roi_height) * 0.40), side_y0 + 1, binary.rows);
    const int tl_x1 = std::clamp(static_cast<int>(static_cast<double>(binary.cols) * 0.35), 1, binary.cols);
    const int tr_x0 = std::clamp(static_cast<int>(static_cast<double>(binary.cols) * 0.65), 0, binary.cols - 1);
    const cv::Mat tl_band = binary(cv::Rect(0, side_y0, tl_x1, side_y1 - side_y0));
    const cv::Mat tr_band = binary(cv::Rect(tr_x0, side_y0, binary.cols - tr_x0, side_y1 - side_y0));
    if (tl_band.total() > 0) {
      top_left_white = static_cast<double>(cv::countNonZero(tl_band)) / static_cast<double>(tl_band.total());
    }
    if (tr_band.total() > 0) {
      top_right_white = static_cast<double>(cv::countNonZero(tr_band)) / static_cast<double>(tr_band.total());
    }
  }

  // ============================================================
  // 9. 连续反向弯判别
  //
  // 普通左/右弯：near 与 far 同方向，继续原来的 70/30。
  // 连续反向弯：near 与 far 分居中心线两侧，且两者偏差都足够大、
  //             差值也足够大，并连续确认若干帧后才进入。
  // 进入后先跟 near，避免 near/far 相互抵消；far 主要用于提前降速。
  // ============================================================
  const bool curve_assist_enabled =
    this->get_parameter("enable_continuous_curve_assist").as_bool();
  const double reverse_curve_min_error =
    std::max(0.0, this->get_parameter("reverse_curve_min_error").as_double());
  const double reverse_curve_threshold =
    std::max(0.0, this->get_parameter("reverse_curve_threshold").as_double());
  const int reverse_curve_confirm_frames = std::max(
    1, static_cast<int>(
      this->get_parameter("reverse_curve_confirm_frames").as_int()));
  const int reverse_curve_clear_frames = std::max(
    1, static_cast<int>(
      this->get_parameter("reverse_curve_clear_frames").as_int()));

  const bool near_valid = near_center.has_value();
  const bool far_valid = far_center.has_value();

  double near_error = 0.0;
  double far_error = 0.0;

  if (near_valid) {
    near_error =
      (near_center.value() - image_center_x) / image_center_x;
    near_error = clamp(near_error, -1.0, 1.0);
  }
  if (far_valid) {
    far_error =
      (far_center.value() - image_center_x) / image_center_x;
    far_error = clamp(far_error, -1.0, 1.0);
  }

  g_curve_assist.near_valid = near_valid;
  g_curve_assist.far_valid = far_valid;
  g_curve_assist.near_error = near_error;
  g_curve_assist.far_error = far_error;
  g_curve_assist.curve_level = 0.0;

  // 路尽头右拐状态机要用到的量，无论本帧是否巡线成功都要带出去，
  // 因为“丢线”本身也是触发条件之一。
  result.near_valid = near_valid;
  result.far_valid = far_valid;
  result.near_error = near_error;
  result.far_error = far_error;
  result.near_fill = near_fill;
  result.far_fill = far_fill;
  result.near_run_width_ratio = near_width_ratio;
  result.top_white_ratio = top_white_ratio;
  result.top_center_white = top_center_white;
  result.top_left_white = top_left_white;
  result.top_right_white = top_right_white;

  // V4：近带车身中轴到左右黑线的物理厘米距离（未扣红区原始白路，3行中位数抗噪）
  result.near_left_cm = -1.0;
  result.near_right_cm = -1.0;
  if (width == 640 && height == 480 && binary.rows > 4) {
    std::vector<double> l_samples;
    std::vector<double> r_samples;
    l_samples.reserve(3);
    r_samples.reserve(3);
    for (const double frac_r : {0.76, 0.83, 0.90}) {
      const int ry_e = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(roi_height) * frac_r)),
        0, binary.rows - 1);
      double cmpp_e = 0.0;
      if (!row_cm_per_px(roi_top + ry_e, width / 2, cmpp_e)) {
        continue;
      }
      const cv::Mat row_e = binary.row(ry_e);
      if (row_e.at<unsigned char>(0, width / 2) != 0) {
        const SideGapPx lg = white_gap_px(row_e, width / 2, -1);
        const SideGapPx rg = white_gap_px(row_e, width / 2, 1);
        if (!lg.hit_image_edge) {
          l_samples.push_back(static_cast<double>(lg.px) * cmpp_e);
        }
        if (!rg.hit_image_edge) {
          r_samples.push_back(static_cast<double>(rg.px) * cmpp_e);
        }
      }
    }
    auto vec_median = [](std::vector<double> & v) -> double {
      std::sort(v.begin(), v.end());
      const size_t n = v.size();
      return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    if (!l_samples.empty()) {
      result.near_left_cm = vec_median(l_samples);
    }
    if (!r_samples.empty()) {
      result.near_right_cm = vec_median(r_samples);
    }
  }

  if (near_valid) {
    g_curve_assist.curve_level =
      std::max(g_curve_assist.curve_level, std::abs(near_error));
  }
  if (far_valid) {
    g_curve_assist.curve_level =
      std::max(g_curve_assist.curve_level, std::abs(far_error));
  }

  bool reverse_curve_candidate = false;
  if (curve_assist_enabled && near_valid && far_valid) {
    const bool opposite_direction = near_error * far_error < 0.0;
    const bool both_significant =
      std::abs(near_error) >= reverse_curve_min_error &&
      std::abs(far_error) >= reverse_curve_min_error;
    const bool large_difference =
      std::abs(far_error - near_error) >= reverse_curve_threshold;

    reverse_curve_candidate =
      opposite_direction && both_significant && large_difference;
  }

  if (!curve_assist_enabled) {
    g_curve_assist.reverse_curve_active = false;
    g_curve_assist.reverse_confirm_count = 0;
    g_curve_assist.reverse_clear_count = 0;
  } else if (reverse_curve_candidate) {
    g_curve_assist.reverse_clear_count = 0;
    g_curve_assist.reverse_confirm_count++;

    if (!g_curve_assist.reverse_curve_active &&
      g_curve_assist.reverse_confirm_count >= reverse_curve_confirm_frames)
    {
      g_curve_assist.reverse_curve_active = true;
      g_curve_assist.reverse_confirm_count = reverse_curve_confirm_frames;
    }
  } else {
    g_curve_assist.reverse_confirm_count = 0;

    if (g_curve_assist.reverse_curve_active) {
      g_curve_assist.reverse_clear_count++;
      if (g_curve_assist.reverse_clear_count >= reverse_curve_clear_frames) {
        g_curve_assist.reverse_curve_active = false;
        g_curve_assist.reverse_clear_count = 0;
      }
    } else {
      g_curve_assist.reverse_clear_count = 0;
    }
  }

  // ============================================================
  // 10. 生成最终目标点
  // ============================================================
  double target_x = static_cast<double>(contour_centroid.x);
  double target_y = static_cast<double>(contour_centroid.y);
  bool local_target_valid = false;

  if (near_valid && far_valid) {
    if (curve_assist_enabled && g_curve_assist.reverse_curve_active) {
      // 连续反向弯：当前弯优先，避免 near/far 一正一负后相互抵消。
      target_x = near_center.value();
      target_y = 0.5 * static_cast<double>(near_y0 + near_y1);
    } else {
      // 普通直道保留 70% near + 30% far；V4 急弯远带误差 >= v4_far_blend_thresh 时提前加大远带权重。
      double w_far = 0.30;
      if (g_v4_far_blend_enable &&
          std::abs(far_error) >= g_v4_far_blend_thresh &&
          (near_error * far_error >= -0.02))
      {
        w_far = clamp(g_v4_far_blend_weight, 0.30, 0.85);
      }
      const double w_near = 1.0 - w_far;
      target_x = w_near * near_center.value() + w_far * far_center.value();

      const double near_y =
        0.5 * static_cast<double>(near_y0 + near_y1);
      const double far_y =
        0.5 * static_cast<double>(far_y0 + far_y1);

      target_y = w_near * near_y + w_far * far_y;
    }
    local_target_valid = true;
  } else if (near_valid) {
    target_x = near_center.value();
    target_y = 0.5 * static_cast<double>(near_y0 + near_y1);
    local_target_valid = true;
  } else if (far_valid) {
    target_x = far_center.value();
    target_y = 0.5 * static_cast<double>(far_y0 + far_y1);
    local_target_valid = true;
  }

  // 优先使用局部前视结果；只有局部完全失败时才退回原最大轮廓质心。
  if (!local_target_valid && !contour_valid) {
    return result;
  }

  // V3h11：记录未叠加 lane_bias / curve_inside_bias 的真实白路前视质心与误差，
  // 供第一环岛跨蓝检测与红锥近区屏蔽 lane_bias 使用，防止人为偏置把质心拉进蓝区误触死停。
  result.raw_centroid = cv::Point2f(
    static_cast<float>(target_x),
    static_cast<float>(target_y));
  result.raw_error = clamp(
    (target_x - image_center_x) / image_center_x,
    -1.0,
    1.0);

  // 岔道目标偏置：把前视目标点整体横移，由巡线自己闭环过去。
  // V3h13 + V3h16：远带已明确向反方向入弯（far<=-0.25 或 far>=+0.25）时立刻释放 lane_bias，
  // 并且 lane_bias 生效时不叠加 curve_inside_bias（防止 +125 px 过冲冲出外边线或撞锥）。
  bool apply_lane_bias = std::abs(lane_bias_) > 1e-3;
  if (apply_lane_bias && g_v3h13_lane_bias_curve_release && g_curve_assist.far_valid) {
    const double lb_far_th = g_v5_bonus_commit_enable ? 0.42 : 0.25;
    if (g_v3h16_lane_bias_far_release) {
      if ((lane_bias_ > 0.0 && g_curve_assist.far_error <= -lb_far_th) ||
          (lane_bias_ < 0.0 && g_curve_assist.far_error >= lb_far_th))
      {
        apply_lane_bias = false;
      }
    } else if (g_curve_assist.near_valid) {
      if ((lane_bias_ > 0.0 && g_curve_assist.near_error <= -0.12 &&
           g_curve_assist.far_error <= -lb_far_th) ||
          (lane_bias_ < 0.0 && g_curve_assist.near_error >= 0.12 &&
           g_curve_assist.far_error >= lb_far_th))
      {
        apply_lane_bias = false;
      }
    }
  }
  if (apply_lane_bias && g_v48_lane_bias_edge_cut) {
    const double lb_cut_cm = g_v5_bonus_commit_enable ? g_v5_bonus_edge_cut_cm : 15.5;
    const bool right_edge_cut =
      lane_bias_ > 0.0 && result.near_right_cm >= 0.0 && result.near_right_cm < lb_cut_cm &&
      (!g_v5_bonus_commit_enable || result.raw_error <= -g_v53_bonus_edge_raw_err_min);
    const bool left_edge_cut =
      lane_bias_ < 0.0 && result.near_left_cm >= 0.0 && result.near_left_cm < lb_cut_cm &&
      (!g_v5_bonus_commit_enable || result.raw_error >= g_v53_bonus_edge_raw_err_min);
    if (right_edge_cut || left_edge_cut) {
      apply_lane_bias = false;
    }
  }
  if (apply_lane_bias) {
    target_x += lane_bias_ * image_center_x;
    target_x = clamp(target_x, 0.0, static_cast<double>(width - 1));
  }

  // 弯道内侧偏置（V3h16：不与 lane_bias 叠加）。
  if (curve_inside_bias_ > 0.0 && !(apply_lane_bias && g_v3h16_no_stack_inside_bias)) {
    const double err_now = (target_x - image_center_x) / image_center_x;
    if (std::abs(err_now) >= curve_inside_error_min_) {
      const double shift =
        (err_now > 0.0 ? 1.0 : -1.0) * curve_inside_bias_ * image_center_x;
      target_x = clamp(target_x + shift, 0.0, static_cast<double>(width - 1));
    }
  }

  result.line_detected = true;
  result.centroid = cv::Point2f(
    static_cast<float>(target_x),
    static_cast<float>(target_y));

  result.error =
    (target_x - image_center_x) / image_center_x;
  result.error = clamp(result.error, -1.0, 1.0);
  result.state = TrackState::TRACKING;

  return result;
}

bool LineFollowerNode::detect_red(
  const cv::Mat & frame_bgr, int roi_top, int roi_bottom,
  const cv::Point2d & line_centroid_roi, double & side_sign,
  cv::Point2d & red_centroid_img, cv::Point2d & div_base_img,
  cv::Point2d & div_target_img) const
{
  side_sign = 0.0;

  // 每次检测先清空当前帧结果。
  g_red_avoid = RedAvoidRuntime{};

  if (!enable_red_filter_ || frame_bgr.empty()) {
    return false;
  }

  roi_top = std::clamp(roi_top, 0, frame_bgr.rows - 1);
  roi_bottom = std::clamp(roi_bottom, roi_top + 1, frame_bgr.rows);

  const cv::Rect roi_rect(
    0,
    roi_top,
    frame_bgr.cols,
    roi_bottom - roi_top);

  const cv::Mat roi =
    frame_bgr(roi_rect);

  cv::Mat hsv;
  cv::cvtColor(
    roi,
    hsv,
    cv::COLOR_BGR2HSV);

  cv::Mat mask1;
  cv::Mat mask2;
  cv::Mat mask;

  cv::inRange(
    hsv,
    cv::Scalar(
      static_cast<double>(red_h_low_1_),
      static_cast<double>(red_s_min_),
      static_cast<double>(red_v_min_)),
    cv::Scalar(
      static_cast<double>(red_h_high_1_),
      255.0,
      255.0),
    mask1);

  cv::inRange(
    hsv,
    cv::Scalar(
      static_cast<double>(red_h_low_2_),
      static_cast<double>(red_s_min_),
      static_cast<double>(red_v_min_)),
    cv::Scalar(
      static_cast<double>(red_h_high_2_),
      255.0,
      255.0),
    mask2);

  cv::bitwise_or(
    mask1,
    mask2,
    mask);

  // 红锥在远处时面积很小。
  // 先做轻量开运算去散点，再闭运算补小孔，避免把一个红锥切成很多碎块。
  const cv::Mat red_kernel =
    cv::getStructuringElement(
      cv::MORPH_RECT,
      cv::Size(3, 3));

  cv::morphologyEx(
    mask,
    mask,
    cv::MORPH_OPEN,
    red_kernel,
    cv::Point(-1, -1),
    1);

  cv::morphologyEx(
    mask,
    mask,
    cv::MORPH_CLOSE,
    red_kernel,
    cv::Point(-1, -1),
    1);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(
    mask,
    contours,
    cv::RETR_EXTERNAL,
    cv::CHAIN_APPROX_SIMPLE);

  if (contours.empty()) {
    return false;
  }

  const double line_aspect_min =
    std::max(
      1.0,
      this->get_parameter("red_line_aspect_ratio_min").as_double());

  const double line_width_ratio_min =
    clamp(
      this->get_parameter("red_line_min_width_ratio").as_double(),
      0.0,
      1.0);

  const double cone_area_ratio_min =
    std::max(
      0.0,
      this->get_parameter("red_cone_area_ratio_threshold").as_double());

  const int cone_min_bbox_width =
    std::max(
      1,
      static_cast<int>(
        this->get_parameter("red_cone_min_bbox_width").as_int()));

  const int cone_min_bbox_height =
    std::max(
      1,
      static_cast<int>(
        this->get_parameter("red_cone_min_bbox_height").as_int()));

  int best_cone_index = -1;
  double best_cone_area = 0.0;

  int best_line_index = -1;
  double best_line_area = 0.0;
  cv::Rect line_union_box{};

  const double roi_area =
    std::max(
      1.0,
      static_cast<double>(mask.total()));

  // 关键变化：
  // 不再“先找最大红色，再判断是不是红线”。
  // 而是逐个轮廓先做红线过滤，再从剩余候选里寻找最大的红锥。
  for (size_t i = 0; i < contours.size(); ++i) {
    const double area =
      cv::contourArea(contours[i]);

    if (area <= 0.0) {
      continue;
    }

    const cv::Rect box =
      cv::boundingRect(contours[i]);

    if (box.width <= 0 ||
        box.height <= 0)
    {
      continue;
    }

    const double aspect_ratio =
      static_cast<double>(box.width) /
      static_cast<double>(box.height);

    const bool looks_like_red_line =
      aspect_ratio >= line_aspect_min &&
      static_cast<double>(box.width) >=
        static_cast<double>(frame_bgr.cols) * line_width_ratio_min;

    // Perspective makes the boundary stripes diagonal and narrow in the camera ROI.
    const cv::Size2f rotated = cv::minAreaRect(contours[i]).size;
    const double length = std::max(rotated.width, rotated.height);
    const double thickness = std::min(rotated.width, rotated.height);
    const bool thin_ground_stripe =
      length >= 24.0 && thickness > 0.0 && thickness <= 0.08 * frame_bgr.cols &&
      length >= 4.0 * thickness && box.width >= 0.40 * box.height;

    if (looks_like_red_line || thin_ground_stripe) {
      if (line_union_box.empty()) {
        line_union_box = box;
      } else {
        line_union_box |= box;
      }
      if (area > best_line_area) {
        best_line_area = area;
        best_line_index = static_cast<int>(i);
      }
      continue;
    }

    // 太小的 bbox 先当噪声。
    if (box.width < cone_min_bbox_width ||
        box.height < cone_min_bbox_height)
    {
      continue;
    }

    // 面积判断改为“当前这个轮廓本身 / ROI”，
    // 不允许多个分散红噪点靠总面积把一个小噪声抬成红锥。
    const double contour_area_ratio =
      area / roi_area;

    if (contour_area_ratio < cone_area_ratio_min) {
      continue;
    }

    if (area > best_cone_area) {
      best_cone_area = area;
      best_cone_index = static_cast<int>(i);
    }
  }

  // The near end of a stripe may be clipped at the bottom of the ROI.
  // Accept a shortened fragment only beside a separate confirmed stripe.
  if (best_cone_index >= 0 && best_line_index >= 0) {
    const auto &fragment = contours[best_cone_index];
    const cv::Rect tip = cv::boundingRect(fragment);
    const cv::Rect stripe = cv::boundingRect(contours[best_line_index]);
    const cv::Size2f axes = cv::minAreaRect(fragment).size;
    const double thin = std::min(axes.width, axes.height);
    const int gap_y = tip.y - stripe.br().y;
    if (tip.br().y == mask.rows && thin > 0 && thin <= mask.cols * 0.03 &&
        std::max(axes.width, axes.height) >= 2.4 * thin &&
        tip.x < stripe.br().x && tip.br().x > stripe.x &&
        gap_y >= 0 && gap_y <= mask.rows * 0.03) {
      best_cone_index = -1;
    }
  }

  // 记录横向红色停车线/红禁停区，供走廊扣区与调试显示。
  if (best_line_index >= 0) {
    const cv::Rect line_box_roi =
      (g_v3h14_red_zone_priority && !line_union_box.empty()) ?
      line_union_box :
      cv::boundingRect(contours[static_cast<size_t>(best_line_index)]);

    g_red_avoid.red_line_detected = true;
    g_red_avoid.red_line_bbox_img =
      cv::Rect(
        line_box_roi.x,
        line_box_roi.y + roi_top,
        line_box_roi.width,
        line_box_roi.height);
  }

  if (best_cone_index < 0 && best_line_index < 0) {
    return false;
  }

  // V3h14：当红禁停区与远处红锥同时出现时，若红禁停区更近（rl_b >= cone_b - 0.08），
  // 优先避让脚边的红禁停区（压到 +30s），避免被远处红锥盖掉。
  bool use_red_line = best_cone_index < 0 && best_line_index >= 0;
  if (g_v3h14_red_zone_priority && best_line_index >= 0 && best_cone_index >= 0 &&
      g_red_avoid.red_line_detected)
  {
    const cv::Rect cone_box_roi = cv::boundingRect(contours[static_cast<size_t>(best_cone_index)]);
    const double cone_b = static_cast<double>(cone_box_roi.br().y) / std::max(1.0, static_cast<double>(mask.rows));
    const double rl_b = static_cast<double>(g_red_avoid.red_line_bbox_img.br().y - roi_top) /
      std::max(1.0, static_cast<double>(mask.rows));
    if (rl_b >= cone_b - 0.08) {
      use_red_line = true;
    }
  }

  const int selected_index =
    use_red_line ? best_line_index : best_cone_index;

  const double selected_area =
    use_red_line ? best_line_area : best_cone_area;

  const cv::Rect box =
    (use_red_line && g_v3h14_red_zone_priority && !line_union_box.empty()) ?
    line_union_box :
    cv::boundingRect(contours[static_cast<size_t>(selected_index)]);

  const double aspect_ratio =
    static_cast<double>(box.width) /
    static_cast<double>(
      std::max(1, box.height));

  const double contour_area_ratio =
    selected_area / roi_area;

  const cv::Point2d red_centroid_roi(
    static_cast<double>(box.x) +
      static_cast<double>(box.width) * 0.5,
    static_cast<double>(box.y) +
      static_cast<double>(box.height) * 0.5);

  // 红锥“底部中心”比 bbox 中心更适合估计与车的近远。
  const cv::Point2d red_bottom_roi(
    static_cast<double>(box.x) +
      static_cast<double>(box.width) * 0.5,
    static_cast<double>(box.y + box.height));

  // 以 ROI 底部中心为根点，连向巡线目标，判断红锥在当前行驶方向左/右。
  cv::Point2d base(
    static_cast<double>(mask.cols) * 0.5,
    static_cast<double>(mask.rows));

  cv::Point2d v_line =
    line_centroid_roi - base;

  if (red_divider_angle_rad_ != 0.0) {
    const double angle =
      v_line.x >= 0.0 ?
      red_divider_angle_rad_ :
      -red_divider_angle_rad_;

    const double c =
      std::cos(angle);

    const double s =
      std::sin(angle);

    v_line =
      cv::Point2d(
        v_line.x * c - v_line.y * s,
        v_line.x * s + v_line.y * c);
  }

  const cv::Point2d v_red =
    red_centroid_roi - base;

  if (use_red_line) {
    // 横向停车线通常横跨道路，单纯用中心点叉积会在中心附近左右抖动。
    // 优先选择 bbox 两侧剩余空间更大的一边绕行；两边近似相等时使用固定方向。
    const double left_space =
      static_cast<double>(box.x);
    const double right_space =
      static_cast<double>(mask.cols - (box.x + box.width));

    if (right_space > left_space + 10.0) {
      // 右侧空间更大 -> 向右绕；按现有语义等价于“障碍在左”。
      side_sign = -1.0;
    } else if (left_space > right_space + 10.0) {
      // 左侧空间更大 -> 向左绕。
      side_sign = 1.0;
    } else {
      const int fallback_direction =
        static_cast<int>(
          this->get_parameter("red_line_fallback_direction").as_int());

      // fallback_direction: -1=向右，+1=向左。
      side_sign = fallback_direction >= 0 ? 1.0 : -1.0;
    }
    // Project a diagonal ground edge toward the vehicle to choose the passing side.
    cv::Vec4f edge;
    cv::fitLine(contours[selected_index], edge, cv::DIST_L2, 0, 0.01, 0.01);
    if (std::abs(edge[1]) > 0.25 && box.height >= 12) {
      const double near_x = edge[2] + (mask.rows - edge[3]) * edge[0] / edge[1];
      side_sign = near_x < mask.cols * 0.5 ? -1.0 : 1.0;
    }
  } else {
    // 图像坐标系 y 轴向下：
    // cross < 0 -> 红锥在当前行驶方向左侧；
    // cross >=0 -> 红锥在当前行驶方向右侧。
    const double cross =
      v_line.x * v_red.y -
      v_line.y * v_red.x;

    side_sign =
      cross >= 0.0 ?
      1.0 :
      -1.0;
  }

  // 转成整图坐标。
  red_centroid_img =
    cv::Point2d(
      red_centroid_roi.x,
      red_centroid_roi.y +
        static_cast<double>(roi_top));

  const cv::Point2d red_bottom_img(
    red_bottom_roi.x,
    red_bottom_roi.y +
      static_cast<double>(roi_top));

  div_base_img =
    cv::Point2d(
      base.x,
      base.y +
        static_cast<double>(roi_top));

  const cv::Point2d rotated_target =
    base + v_line;

  div_target_img =
    cv::Point2d(
      rotated_target.x,
      rotated_target.y +
        static_cast<double>(roi_top));

  // 保存当前红色目标几何信息，供 image_callback 动态避障和调试图使用。
  g_red_avoid.valid = true;
  g_red_avoid.is_red_line = use_red_line;
  g_red_avoid.bbox_img =
    cv::Rect(
      box.x,
      box.y + roi_top,
      box.width,
      box.height);

  g_red_avoid.center_img =
    red_centroid_img;

  g_red_avoid.bottom_img =
    red_bottom_img;

  g_red_avoid.aspect_ratio =
    aspect_ratio;

  g_red_avoid.contour_area_ratio =
    contour_area_ratio;

  const double roi_h =
    std::max(
      1,
      roi_bottom - roi_top);

  g_red_avoid.bottom_ratio =
    clamp(
      (red_bottom_img.y -
        static_cast<double>(roi_top)) /
        static_cast<double>(roi_h),
      0.0,
      1.0);

  return true;
}

std::string LineFollowerNode::state_to_string(TrackState state) const
{
  switch (state) {
    case TrackState::TRACKING:
      return "tracking";
    case TrackState::YELLOW_LINE_DETECTED:
      return "yellow_line_detected";
    case TrackState::LOST:
    default:
      return "lost";
  }
}

void LineFollowerNode::publish_cmd_vel(double linear_speed, double yaw_rate, bool publish_stop){
  geometry_msgs::msg::Twist cmd;
  cmd.linear.x = linear_speed;
  cmd.angular.z = yaw_rate;
  cmd_vel_pub_->publish(cmd);

  // If we are stopping due to yellow/permanent stop, also publish stop command to stop topic
  if (stop_pub_ && publish_stop && (linear_speed == 0.0 && yaw_rate == 0.0))
  {
    stop_pub_->publish(cmd);
  }
}

void LineFollowerNode::publish_state(TrackState state)
{
  std_msgs::msg::String msg;
  msg.data = state_to_string(state);
  state_pub_->publish(msg);
}

void LineFollowerNode::publish_centroid(double norm_x, double norm_y)
{
  if (!centroid_pub_) {
    return;
  }
  geometry_msgs::msg::Point msg;
  msg.x = norm_x;
  msg.y = norm_y;
  centroid_pub_->publish(msg);
}

void LineFollowerNode::publish_debug_image(
  const sensor_msgs::msg::Image::ConstSharedPtr & source,
  const cv::Mat & frame_bgr,
  const ProcessingResult & result) const
{
  if (!debug_enabled_ || result.binary_mask.empty()) {
    return;
  }

  cv::Mat overlay = frame_bgr.clone();
  cv::Mat mask_color;
  cv::cvtColor(result.binary_mask, mask_color, cv::COLOR_GRAY2BGR);

  cv::Mat blended;
  cv::addWeighted(result.roi_bgr, 0.6, mask_color, 0.4, 0.0, blended);

  blended.copyTo(
    overlay(cv::Rect(
      0,
      result.roi_top,
      result.roi_bgr.cols,
      result.roi_bgr.rows)));

  // 只有白色巡线有效时才绘制道路框、目标红点和分界线。
  if (result.line_detected) {
    if (result.bounding_box.width > 0 && result.bounding_box.height > 0) {
      cv::rectangle(
        overlay,
        cv::Rect(
          result.bounding_box.x,
          result.bounding_box.y + result.roi_top,
          result.bounding_box.width,
          result.bounding_box.height),
        cv::Scalar(0, 255, 0),
        2);
    }

    const cv::Point centroid(
      static_cast<int>(result.centroid.x),
      static_cast<int>(result.centroid.y) + result.roi_top);

    // 红点 = 新的“局部前视白色通道中心”目标点
    cv::circle(overlay, centroid, 8, cv::Scalar(0, 0, 255), -1);

    cv::line(
      overlay,
      cv::Point(overlay.cols / 2, result.roi_top),
      cv::Point(overlay.cols / 2, result.roi_bottom),
      cv::Scalar(0, 255, 255),
      2);

    // 底部中心 -> 当前巡线目标点
    cv::Point2d base(
      static_cast<double>(frame_bgr.cols) * 0.5,
      static_cast<double>(result.roi_bottom));

    cv::Point2d v_line(
      static_cast<double>(result.centroid.x) - base.x,
      static_cast<double>(result.centroid.y + result.roi_top) - base.y);

    if (red_divider_angle_rad_ != 0.0) {
      const double angle =
        v_line.x >= 0.0 ? red_divider_angle_rad_ : -red_divider_angle_rad_;
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      v_line = cv::Point2d(
        v_line.x * c - v_line.y * s,
        v_line.x * s + v_line.y * c);
    }

    const cv::Point2d target = base + v_line;
    cv::line(overlay, base, target, cv::Scalar(0, 255, 255), 2);

    // 当前帧红锥调试信息。
    if (last_red_overlay_valid_ && g_red_avoid.valid) {
      cv::rectangle(
        overlay,
        g_red_avoid.bbox_img,
        cv::Scalar(0, 0, 255),
        2);

      cv::circle(
        overlay,
        g_red_avoid.center_img,
        6,
        cv::Scalar(0, 0, 255),
        -1);

      // 红锥底部中心：用黄色点表示实际用于近远判断的位置。
      cv::circle(
        overlay,
        g_red_avoid.bottom_img,
        6,
        cv::Scalar(0, 255, 255),
        -1);

      char red_text[200];
      std::snprintf(
        red_text,
        sizeof(red_text),
        "%s bottom=%.2f risk=%.2f area=%.4f %s%s",
        g_red_avoid.is_red_line ? "RED_LINE" : "CONE",
        g_red_avoid.bottom_ratio,
        g_red_avoid.risk,
        g_red_avoid.contour_area_ratio,
        g_red_avoid.in_corridor ? "IN_PATH " : "OUT_PATH ",
        g_red_avoid.very_close ? "VERY_CLOSE" : "");

      cv::putText(
        overlay,
        red_text,
        cv::Point(10, 90),
        cv::FONT_HERSHEY_SIMPLEX,
        0.50,
        cv::Scalar(0, 0, 255),
        2);
    }

    // 横向红色停车线单独标记；它同样会进入避障，但不会停车。
    if (g_red_avoid.red_line_detected) {
      cv::rectangle(
        overlay,
        g_red_avoid.red_line_bbox_img,
        cv::Scalar(255, 0, 255),
        2);

      cv::putText(
        overlay,
        "RED LINE AVOID",
        cv::Point(
          g_red_avoid.red_line_bbox_img.x,
          std::max(
            20,
            g_red_avoid.red_line_bbox_img.y - 5)),
        cv::FONT_HERSHEY_SIMPLEX,
        0.50,
        cv::Scalar(255, 0, 255),
        2);
    }
  }

  if (this->get_parameter("enable_continuous_curve_assist").as_bool()) {
    const char * curve_mode =
      g_curve_assist.reverse_curve_active ? "REV_CURVE" : "NORMAL";
    char curve_text[160];
    std::snprintf(
      curve_text, sizeof(curve_text),
      "%s near=%+.2f far=%+.2f level=%.2f",
      curve_mode, g_curve_assist.near_error, g_curve_assist.far_error,
      g_curve_assist.curve_level);
    cv::putText(
      overlay, curve_text, cv::Point(10, 60),
      cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 0), 2);
  }

  // 路尽头右拐状态：现场调试时可以直接看到是否触发/是否重新捕获到白路。
  if (this->get_parameter("enable_road_end_right_turn").as_bool()) {
    const char * phase_text = "IDLE";
    switch (g_corner.phase) {
      case CornerPhase::COMMIT:
        phase_text = "COMMIT";
        break;
      case CornerPhase::SEARCH:
        phase_text = "SEARCH";
        break;
      case CornerPhase::DONE:
        phase_text = "STOPPED";
        break;
      default:
        phase_text = "IDLE";
        break;
    }
    char corner_text[200];
    std::snprintf(
      corner_text, sizeof(corner_text),
      "ROAD_END %s nfill=%.2f ffill=%.2f top=%.2f hits=%d",
      phase_text, result.near_fill, result.far_fill, result.top_white_ratio,
      g_corner.road_end_frames);
    cv::putText(
      overlay, corner_text, cv::Point(10, 120),
      cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 165, 255), 2);
  }

  if (result.yellow_line_detected) {
    cv::putText(
      overlay,
      "YELLOW LINE DETECTED!",
      cv::Point(10, 30),
      cv::FONT_HERSHEY_SIMPLEX,
      1.0,
      cv::Scalar(0, 255, 255),
      2);
  }

  cv_bridge::CvImage debug_image;
  debug_image.header = source->header;
  debug_image.encoding = "bgr8";
  debug_image.image = overlay;

  debug_pub_.publish(debug_image.toImageMsg());
}

double LineFollowerNode::clamp(double value, double min_value, double max_value)
{
  return std::max(min_value, std::min(value, max_value));
}

}  // namespace line_follower

