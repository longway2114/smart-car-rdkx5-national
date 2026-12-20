#pragma once

#include <memory>
#include <optional>
#include <string>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <image_transport/image_transport.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>

namespace line_follower
{

enum class TrackState
{
  LOST = 0,
  TRACKING,
  YELLOW_LINE_DETECTED
};

struct ProcessingResult
{
  bool line_detected{false};
  bool yellow_line_detected{false};

  cv::Rect bounding_box{};
  cv::Point2f centroid{0.0F, 0.0F};
  cv::Point2f raw_centroid{0.0F, 0.0F};

  double error{0.0};
  double raw_error{0.0};
  TrackState state{TrackState::LOST};

  cv::Mat roi_bgr;
  cv::Mat binary_mask;

  int roi_top{0};
  int roi_bottom{0};

  // ============================================================
  // 路尽头右拐需要的中间量
  //
  // near/far 两条采样带的“满宽程度”和“找到的通道宽度”，
  // 用来区分：
  //   普通窄路巡线（通道有边界，fill < 1）
  //   岔道直道尽头 / 路口（两条带都满宽，fill ≈ 1）
  // top_white_ratio 是 ROI 最上面 25% 的白色占比，
  // 它掉下去表示“正前方已经没有白路”，也就是路到头了。
  // ============================================================
  bool near_valid{false};
  bool far_valid{false};

  double near_error{0.0};
  double far_error{0.0};

  double near_fill{0.0};
  double far_fill{0.0};

  double near_run_width_ratio{0.0};
  double top_white_ratio{0.0};
  // V4：近带车身中轴到左右黑线的物理厘米距离（未扣红区原始白路）
  double near_left_cm{-1.0};
  double near_right_cm{-1.0};
  // V4.11：远距黄线底部占比（供提前预减速，防高速过线）
  double yellow_bottom_ratio{0.0};
  // V4.12：环岛切线出口蓝V双分支Y口检测三区白占比（中上缺白 + 左上/右上双分支）
  double top_center_white{1.0};
  double top_left_white{0.0};
  double top_right_white{0.0};
  // V5.0：顶带远瞻中心（ROI 顶部 8%~28%，用于 0.60 m/s 高速入 90° 弯提前 1m 预减速）
  bool top_valid{false};
  double top_error{0.0};
};

class LineFollowerNode : public rclcpp::Node
{
public:
  LineFollowerNode();

private:
  void declare_parameters();
  void setup_interfaces();

  void start_callback(const std_msgs::msg::Bool::SharedPtr msg);
  void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr & msg);

  std::optional<ProcessingResult> process_image(const cv::Mat & frame_bgr) const;

  bool detect_red(
    const cv::Mat & frame_bgr,
    int roi_top,
    int roi_bottom,
    const cv::Point2d & line_centroid_roi,
    double & side_sign,
    cv::Point2d & red_centroid_img,
    cv::Point2d & div_base_img,
    cv::Point2d & div_target_img) const;

  std::string state_to_string(TrackState state) const;

  void publish_cmd_vel(
    double linear_speed,
    double yaw_rate,
    bool publish_stop);

  void publish_state(TrackState state);
  void publish_centroid(double norm_x, double norm_y);

  void publish_debug_image(
    const sensor_msgs::msg::Image::ConstSharedPtr & source,
    const cv::Mat & frame_bgr,
    const ProcessingResult & result) const;

  static double clamp(double value, double min_value, double max_value);

  // ============================================================
  // Topics
  // ============================================================
  std::string image_topic_;
  std::string cmd_vel_topic_;
  std::string debug_image_topic_;
  std::string line_state_topic_;
  std::string start_topic_;
  std::string stop_cmd_topic_;
  std::string line_centroid_topic_;

  // ============================================================
  // Basic motion
  // ============================================================
  double target_speed_{0.6};
  double max_speed_{1.0};
  double min_speed_{0.0};
  double max_yaw_rate_{1.2};
  double kp_{1.8};

  // ============================================================
  // ROI / image processing
  // ============================================================
  double roi_top_ratio_{0.5};
  double roi_bottom_ratio_{0.05};

  int gaussian_kernel_{5};
  double binary_threshold_{160.0};
  int morph_kernel_{5};
  int morph_iterations_{2};
  double min_contour_area_{2000.0};
  bool invert_binary_{false};

  cv::Mat morph_element_;

  // ============================================================
  // White road filter
  // ============================================================
  bool use_white_filter_{false};
  int white_h_low_{0};
  int white_h_high_{180};
  int white_s_max_{60};
  int white_v_min_{180};

  // ============================================================
  // Yellow line
  // ============================================================
  bool use_yellow_filter_{false};
  int yellow_h_low_{20};
  int yellow_h_high_{40};
  int yellow_s_min_{80};
  int yellow_v_min_{120};
  double yellow_area_ratio_threshold_{0.1};
  double yellow_stop_duration_{1.0};
  int yellow_permanent_count_{5};

  // 新增：同一条实体黄线只计数一次
  bool yellow_line_latched_{false};
  int yellow_clear_frames_{0};
  int yellow_clear_frames_required_{10};

  bool yellow_line_stop_active_{false};
  int yellow_line_detection_count_{0};
  bool permanent_stop_{false};
  rclcpp::Time yellow_line_detection_time_;

  // ============================================================
  // Intersection probe
  // ============================================================
  bool enable_intersection_probe_{false};
  int intersection_band_height_{50};
  double intersection_dark_ratio_threshold_{0.9};
  double intersection_turn_speed_{0.2};
  double intersection_turn_yaw_rate_{0.8};
  double intersection_turn_duration_{1.0};
  double intersection_cooldown_{2.0};

  bool intersection_active_{false};
  rclcpp::Time intersection_end_time_;
  rclcpp::Time intersection_cooldown_until_;

  // ============================================================
  // Red obstacle avoidance
  // ============================================================
  bool enable_red_filter_{false};
  int red_h_low_1_{0};
  int red_h_high_1_{10};
  int red_h_low_2_{160};
  int red_h_high_2_{180};
  int red_s_min_{100};
  int red_v_min_{80};
  double red_area_ratio_threshold_{0.005};
  double red_turn_yaw_{0.6};
  double red_turn_linear_{0.0};
  double red_turn_duration_{1.0};
  int red_vote_frames_{8};
  double red_divider_angle_deg_{0.0};
  double red_divider_angle_rad_{0.0};

  int red_left_votes_{0};
  int red_right_votes_{0};
  bool red_center_escape_enable_{false};
  bool red_turning_{false};
  double red_turn_yaw_cmd_{0.0};
  rclcpp::Time red_turn_end_time_;

  bool last_red_overlay_valid_{false};
  cv::Point2d last_red_center_img_{0.0, 0.0};
  cv::Point2d last_div_base_img_{0.0, 0.0};
  cv::Point2d last_div_target_img_{0.0, 0.0};

  // ============================================================
  // Line state / runtime state
  // ============================================================
  double line_lost_stop_time_{0.8};
  double speed_gain_damping_{0.5};
  bool publish_debug_image_{true};

  bool start_enabled_{false};
  TrackState last_state_{TrackState::LOST};
  rclcpp::Time last_detection_time_;

  // ============================================================
  // ROS interfaces
  // ============================================================
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr stop_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr centroid_pub_;

  image_transport::Subscriber image_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr start_sub_;

  // 里程计：路尽头右拐按“转过多少度”收口，而不是死等视觉重新捕获。
  // 现场日志显示只看视觉会一直转到 172°，压线/撞锥就是这么来的。
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  bool odom_valid_{false};
  double odom_yaw_{0.0};
  double odom_forward_ = 0.0;
  cv::Point2d odom_position_{};
  rclcpp::Time odom_stamp_;

  // ============================================================
  // 岔道“目标偏置”
  //
  // 数字识别决策后不再发开环转向脉冲，而是把一个横向偏置交给巡线：
  // 巡线把目标点整体平移，自己闭环把车带到目标车道。
  // 好处：不会被巡线拉回原中心线，也不会因为脉冲太大甩出赛道。
  // ============================================================
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr lane_bias_sub_;
  double lane_bias_{0.0};
  double lane_bias_timeout_{1.5};
  rclcpp::Time lane_bias_stamp_;

  // 弯道内侧偏置：红锥摆在外道，车不能一直贴外道跑。
  double curve_inside_bias_{0.10};
  double curve_inside_error_min_{0.12};

  image_transport::Publisher debug_pub_;
  bool debug_enabled_{false};
};

}  // namespace line_follower
