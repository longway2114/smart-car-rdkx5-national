#include <algorithm>
#include <array>
#include <optional>
#include <chrono>
#include <cctype>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <ai_msgs/msg/perception_targets.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>

namespace
{
constexpr double kDefaultConfThreshold = 0.6;
constexpr int kDefaultDetFrameWidth = 640;
constexpr int kDefaultDetFrameHeight = 480;
constexpr double kDefaultTurnCooldown = 0.3;
constexpr double kDefaultTurnDuration = 0.6;
constexpr double kDefaultTurnLinear = 0.3;
constexpr double kDefaultYawGain = 1.0;
constexpr double kDefaultMaxYaw = 1.2;
constexpr double kDefaultYAlignTolerance = 0.06;
constexpr double kDefaultTurnDirectionSign = -1.0;  // 正值时 digit 在右转右，负值则相反
constexpr double kDefaultCentroidTimeout = 0.5;
constexpr const char * kDefaultLineCentroidTopic = "line_follower/centroid";
constexpr const char * kDefaultStateTopic = "line_follower/track_state";
}  // namespace

class DetectionTurnController : public rclcpp::Node
{
public:
  DetectionTurnController()
  : Node("detection_turn_controller")
  {
    detection_topic_ = this->declare_parameter<std::string>("detection_topic", "hobot_dnn_detection");
    state_topic_ = this->declare_parameter<std::string>("state_topic", kDefaultStateTopic);
    cmd_vel_topic_ = this->declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel_detection");

    conf_threshold_ = this->declare_parameter<double>("confidence_threshold", kDefaultConfThreshold);
    det_frame_width_ = this->declare_parameter<int>("det_frame_width", kDefaultDetFrameWidth);
    det_frame_height_ = this->declare_parameter<int>("det_frame_height", kDefaultDetFrameHeight);
    turn_cooldown_ = this->declare_parameter<double>("turn_cooldown", kDefaultTurnCooldown);
    turn_duration_ = this->declare_parameter<double>("turn_duration", kDefaultTurnDuration);
    turn_linear_ = this->declare_parameter<double>("turn_linear", kDefaultTurnLinear);
    yaw_gain_ = this->declare_parameter<double>("yaw_gain", kDefaultYawGain);
    max_yaw_rate_ = this->declare_parameter<double>("max_yaw_rate", kDefaultMaxYaw);
    y_align_tolerance_ = this->declare_parameter<double>("y_align_tolerance", kDefaultYAlignTolerance);
    turn_direction_sign_ = this->declare_parameter<double>("turn_direction_sign", kDefaultTurnDirectionSign);

    line_centroid_topic_ = this->declare_parameter<std::string>(
      "line_centroid_topic", kDefaultLineCentroidTopic);
    centroid_timeout_ = this->declare_parameter<double>("centroid_timeout", kDefaultCentroidTimeout);

    // 岔道决策：按两张牌在画面中的相对位置确认左右。
    digit_policy_ = this->declare_parameter<std::string>("digit_policy", "max");
    digit_fixed_ = static_cast<int>(this->declare_parameter<int>("digit_fixed", 0));
    // Require a confirmed pair before committing a lane change.
    vote_y_tolerance_ = std::max(y_align_tolerance_,
      this->declare_parameter<double>("digit_vote_y_tolerance", 0.13));
    pair_max_separation_y_ =
      this->declare_parameter<double>("digit_pair_max_separation_y", 0.18);
    pair_min_separation_x_ =
      this->declare_parameter<double>("digit_pair_min_separation_x", 0.06);
    const int digit_min_votes =
      static_cast<int>(this->declare_parameter<int>("digit_min_votes", 2));
    digit_min_votes_ = std::max(1, digit_min_votes);
    digit_memory_seconds_ = std::max(
      0.2, this->declare_parameter<double>("digit_memory_seconds", 2.0));
    // >0 时启用“按目标转角转向”：先定转多少度，再按角速度反算脉冲时长。
    turn_angle_deg_ = this->declare_parameter<double>("turn_angle_deg", 16.0);
    turn_min_yaw_speed_ = this->declare_parameter<double>("turn_min_yaw_speed", 0.35);

    // 目标偏置模式（推荐）：决策后不发转向脉冲，而是给巡线一个横向偏置，
    // 由巡线闭环把车带到目标车道。不会和巡线对抗，也不会甩出赛道。
    use_lane_bias_ = this->declare_parameter<bool>("use_lane_bias", true);
    lane_bias_ = this->declare_parameter<double>("lane_bias", 0.15);
    lane_bias_seconds_ = this->declare_parameter<double>("lane_bias_seconds", 1.5);
    // V5.0：数字中心闭环视觉制导（实时把锁定大数字拉到车底盘正中 x=0.50 并保持车尾完全碾过）
    v5_digit_homing_enable_ = this->declare_parameter<bool>("v5_digit_homing_enable", true);
    v5_homing_gain_ = this->declare_parameter<double>("v5_homing_gain", 1.05);
    v5_homing_max_bias_ = this->declare_parameter<double>("v5_homing_max_bias", 0.48);
    v5_homing_tail_sec_ = this->declare_parameter<double>("v5_homing_tail_sec", 0.55);
    // V5.3：清晰构图门控 + 看不全/贴脸未锁时自动直线倒车重看（经 /cmd_vel_detection，仍让位给黄线停车）
    v53_clean_lock_enable_ = this->declare_parameter<bool>("v53_clean_lock_enable", true);
    v53_lock_min_x_ = this->declare_parameter<double>("v53_lock_min_x", 0.08);
    v53_lock_max_x_ = this->declare_parameter<double>("v53_lock_max_x", 0.88);
    v53_lock_min_y_ = this->declare_parameter<double>("v53_lock_min_y", 0.45);
    v53_lock_max_cx_err_ = this->declare_parameter<double>("v53_lock_max_cx_err", 0.22);
    v53_digit_backup_enable_ = this->declare_parameter<bool>("v53_digit_backup_enable", true);
    v53_backup_trigger_y_ = this->declare_parameter<double>("v53_backup_trigger_y", 0.62);
    v53_backup_max_lock_y_ = this->declare_parameter<double>("v53_backup_max_lock_y", 0.68);
    v53_backup_max_cx_err_ = this->declare_parameter<double>("v53_backup_max_cx_err", 0.26);
    v53_backup_speed_ = this->declare_parameter<double>("v53_backup_speed", -0.16);
    v53_backup_dist_m_ = this->declare_parameter<double>("v53_backup_dist_m", 0.35);
    v53_backup_min_dist_m_ = this->declare_parameter<double>("v53_backup_min_dist_m", 0.20);
    v53_backup_max_sec_ = this->declare_parameter<double>("v53_backup_max_sec", 2.4);
    v53_backup_settle_sec_ = this->declare_parameter<double>("v53_backup_settle_sec", 0.65);
    v53_backup_cooldown_sec_ = this->declare_parameter<double>("v53_backup_cooldown_sec", 8.0);
    bias_pub_ = this->create_publisher<std_msgs::msg::Float32>(
      this->declare_parameter<std::string>("lane_bias_topic", "line_follower/lane_bias"), 10);

    resume_distance_ = std::max(0.0,
      this->declare_parameter<double>("lane_bias_resume_distance", 0.0));
    if (resume_distance_ > 0.0) {
      final_cmd_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        this->declare_parameter<std::string>("final_cmd_topic", "/cmd_vel"), 10,
        [this](const geometry_msgs::msg::Twist & cmd) {
          final_forward_ = cmd.linear.x > 0.01;
          final_cmd_time_ = this->now();
        });
    }
    if (resume_distance_ > 0.0 || v53_digit_backup_enable_) {
      odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        this->declare_parameter<std::string>("odom_topic", "/odom"), rclcpp::SensorDataQoS(),
        [this](const nav_msgs::msg::Odometry & msg) {
          const auto now = this->now();
          const double dt = (now - odom_time_).seconds();
          odom_time_ = now;
          if (dt <= 0.0 || dt > 0.20) {
            return;
          }
          const double forward = msg.twist.twist.linear.x;
          if (!std::isfinite(forward)) {
            return;
          }
          if (backup_phase_ == BackupPhase::REVERSE && forward < -0.01) {
            backup_dist_m_ += std::abs(forward) * dt;
          }
          if (resume_distance_ > 0.0 && bias_pending_ && !stopped_at_yellow_ && final_forward_ &&
            (now - final_cmd_time_).seconds() <= 0.25 && forward > 0.01)
          {
            if (resume_travel_ == 0.0) {
              RCLCPP_INFO(get_logger(), "[digit resume] forward odometry confirmed");
            }
            resume_travel_ += forward * dt;
          }
        });
    }

    detection_sub_ = this->create_subscription<ai_msgs::msg::PerceptionTargets>(
      detection_topic_, rclcpp::QoS(10).best_effort(),
      std::bind(&DetectionTurnController::detection_callback, this, std::placeholders::_1));

    centroid_sub_ = this->create_subscription<geometry_msgs::msg::Point>(
      line_centroid_topic_, rclcpp::QoS(10),
      std::bind(&DetectionTurnController::centroid_callback, this, std::placeholders::_1));

    state_sub_ = this->create_subscription<std_msgs::msg::String>(
      state_topic_, rclcpp::QoS(10),
      std::bind(&DetectionTurnController::state_callback, this, std::placeholders::_1));

    start_sub_ = this->create_subscription<std_msgs::msg::Bool>(
      this->declare_parameter<std::string>("start_topic", "line_follower/start_cmd"), 10,
      [this](const std_msgs::msg::Bool & msg) {
        if (enabled_ && !msg.data) {
          clear_session();
          stopped_at_yellow_ = false;
        }
        enabled_ = msg.data;
      });
    cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);

    publish_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(50), std::bind(&DetectionTurnController::on_timer, this));

    RCLCPP_INFO(
      get_logger(),
      "Detection turn controller listening detections '%s', centroid '%s', publishing '%s'",
      detection_topic_.c_str(), line_centroid_topic_.c_str(), cmd_vel_topic_.c_str());
  }

private:
  enum class BackupPhase
  {
    NONE = 0,
    REVERSE = 1,
    SETTLE = 2
  };
  struct Candidate
  {
    double conf;
    double x;
    double y;
    double bot;
  };
  struct Vote
  {
    int digit;
    int slot;  // 0 = left (<0.5), 1 = right (>=0.5)
    int count;
    double score;
    double conf;
    Candidate last;
    double last_seen;
  };

  static int parse_digit_label(const std::string & label)
  {
    if (label.empty()) {
      return -1;
    }
    size_t start = (label[0] == 'd' || label[0] == 'D') ? 1 : 0;
    if (start >= label.size()) {
      return -1;
    }
    for (size_t i = start; i < label.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(label[i]))) {
        return -1;
      }
    }
    int value = -1;
    try {
      value = std::stoi(label.substr(start));
    } catch (...) {
      return -1;
    }
    if (value >= 1 && value <= 8) {
      return value;
    }
    return -1;
  }

  void centroid_callback(const geometry_msgs::msg::Point::SharedPtr msg)
  {
    if (!msg) {
      return;
    }
    last_centroid_norm_x_ = std::clamp(static_cast<double>(msg->x), 0.0, 1.0);
    last_centroid_norm_y_ = std::clamp(static_cast<double>(msg->y), 0.0, 1.0);
    last_centroid_time_ = this->now();
  }

  void abort_backup(const char * reason, double now_s)
  {
    if (backup_phase_ != BackupPhase::NONE) {
      RCLCPP_INFO(get_logger(), "[v53-backup] aborted (%s) dist=%.2fm", reason, backup_dist_m_);
      backup_phase_ = BackupPhase::NONE;
      backup_cooldown_until_ = std::max(backup_cooldown_until_, now_s + 2.0);
    }
  }

  void clear_session()
  {
    votes_.clear();
    decision_locked_ = false;
    turning_ = false;
    bias_pending_ = false;
    wait_after_yellow_ = false;
    homing_digit_ = 0;
    homing_passed_ = false;
    homing_tail_until_ = -1e9;
    homing_bias_val_ = 0.0;
    backup_phase_ = BackupPhase::NONE;
    if (bias_active_) {
      bias_active_ = false;
      bias_pub_->publish(std_msgs::msg::Float32{});
    }
    turn_cooldown_until_ = this->now();
  }

  void state_callback(const std_msgs::msg::String::SharedPtr msg)
  {
    if (!enabled_) {
      return;
    }
    const auto & state = msg->data;
    const double now_s = this->now().seconds();
    if (state == "road_end_turn") {
      corner_suppress_until_ = this->now() + rclcpp::Duration::from_seconds(1.2);
      clear_session();
    }
    if (state == "lost") {
      abort_backup("track_lost", now_s);
    }
    if (state == "yellow_line_detected" && !stopped_at_yellow_) {
      turning_ = false;
      abort_backup("yellow_line", now_s);
      wait_after_yellow_ = resume_distance_ > 0.0;
      resume_travel_ = 0.0;
      final_forward_ = false;
      if (bias_pending_ || bias_active_) {
        // A new stop line invalidates the previous line's pending or active choice.
        clear_session();
        wait_after_yellow_ = resume_distance_ > 0.0;
      }
    }
    stopped_at_yellow_ = state == "yellow_line_detected";
  }

  void detection_callback(const ai_msgs::msg::PerceptionTargets::SharedPtr msg)
  {
    const auto now = this->now();
    if (!msg || !enabled_ || now < corner_suppress_until_ ||
      (now - last_centroid_time_).seconds() > centroid_timeout_)
    {
      return;
    }

    const double now_s = now.seconds();
    const double width = std::max(1, det_frame_width_);
    const double height = std::max(1, det_frame_height_);
    // V3h14：按 (slot, digit) 记录本帧候选（slot 0=左, 1=右），防止左右两张牌被临时同判为 8 时互相覆盖；
    // 近处下界放宽到 ny<=0.92，保留近距高置信度（0.85~0.95）纠偏帧。
    const double y_lower_max = std::max(0.92, last_centroid_norm_y_ + vote_y_tolerance_);
    struct LiveDet { int digit; double conf; double x; double y; double bot; };
    std::vector<LiveDet> all_live;
    std::array<std::array<std::optional<Candidate>, 8>, 2> slot_cands{};
    std::array<std::optional<Candidate>, 8> candidates{};
    for (const auto & target : msg->targets) {
      for (const auto & roi : target.rois) {
        const int digit = parse_digit_label(roi.type);
        if (digit < 0 || roi.rect.width <= 0 || roi.rect.height <= 0) {
          continue;
        }
        const double x = (roi.rect.x_offset + 0.5 * roi.rect.width) / width;
        const double y = (roi.rect.y_offset + 0.5 * roi.rect.height) / height;
        const double bot = (roi.rect.y_offset + roi.rect.height) / height;
        if (roi.confidence >= conf_threshold_) {
          all_live.push_back(LiveDet{digit, roi.confidence, x, y, bot});
        }
        if (y < last_centroid_norm_y_ - vote_y_tolerance_ || y > y_lower_max) {
          continue;
        }
        // Keep the decision locked while either selected card is still visible.
        if (decision_locked_ && (digit == locked_digits_[0] || digit == locked_digits_[1])) {
          last_locked_seen_ = now_s;
        }
        if (roi.confidence < conf_threshold_) {
          continue;
        }
        const int slot = (x < 0.50) ? 0 : 1;
        auto & sc = slot_cands[slot][digit - 1];
        if (!sc || roi.confidence > sc->conf) {
          sc = Candidate{roi.confidence, x, y, bot};
        }
        auto & candidate = candidates[digit - 1];
        if (!candidate || roi.confidence > candidate->conf) {
          candidate = Candidate{roi.confidence, x, y, bot};
        }
      }
    }

    // V5.0：实时追踪已锁定大数字的画面中心 x，闭环更新偏置把大数字拉到车身正中（x=0.50）
    if (v5_digit_homing_enable_ && (bias_active_ || bias_pending_) && homing_digit_ > 0) {
      std::optional<LiveDet> best_live;
      for (const auto & ld : all_live) {
        if (ld.digit == homing_digit_ &&
            std::abs(ld.x - homing_x_) <= 0.32 &&
            ld.y >= homing_y_ - 0.15)
        {
          if (!best_live || ld.conf > best_live->conf) {
            best_live = ld;
          }
        }
      }
      if (!best_live) {
        // 贴底帧类别偶发跳变（如 3->8）时按空间位置连续追踪同一张牌
        for (const auto & ld : all_live) {
          if (std::abs(ld.x - homing_x_) <= 0.18 &&
              ld.y >= std::max(0.60, homing_y_ - 0.06))
          {
            if (!best_live || ld.conf > best_live->conf) {
              best_live = ld;
            }
          }
        }
      }
      if (best_live) {
        homing_x_ = best_live->x;
        homing_y_ = best_live->y;
        homing_bot_ = std::max(homing_bot_, best_live->bot);
        homing_seen_ = now_s;
        last_locked_seen_ = now_s;
        const double err_x = homing_x_ - 0.50;
        const double raw_b = std::clamp(
          v5_homing_gain_ * (2.0 * err_x), -v5_homing_max_bias_, v5_homing_max_bias_);
        homing_bias_val_ = 0.75 * raw_b + 0.25 * homing_bias_val_;
        if (best_live->bot >= 0.80) {
          homing_passed_ = true;
          homing_tail_until_ = std::max(homing_tail_until_, now_s + v5_homing_tail_sec_);
        }
      }
    }

    // V5.3：倒车重看期间（REVERSE）暂停投票，监控是否已经把两张数字完整拉入画面中心（或安全护边）
    if (backup_phase_ == BackupPhase::REVERSE) {
      if (std::abs(last_centroid_norm_x_ - 0.50) > 0.36) {
        backup_phase_ = BackupPhase::SETTLE;
        settle_start_s_ = now_s;
        votes_.clear();
        RCLCPP_INFO(get_logger(),
          "[v53-backup] edge guard settle cx=%.2f dist=%.2fm",
          last_centroid_norm_x_, backup_dist_m_);
        return;
      }
      // 统计当前帧是否已清晰看到左右两张独立数字牌且都回到理想观测区（Y≈55~100cm）
      std::vector<LiveDet> framed;
      for (const auto & ld : all_live) {
        if (ld.x >= 0.12 && ld.x <= 0.88 && ld.y >= 0.44 && ld.y <= 0.58) {
          framed.push_back(ld);
        }
      }
      bool two_framed = false;
      for (size_t i = 0; i < framed.size() && !two_framed; ++i) {
        for (size_t j = i + 1; j < framed.size(); ++j) {
          if (std::abs(framed[i].x - framed[j].x) >= 0.14 &&
              std::abs(framed[i].y - framed[j].y) <= 0.15)
          {
            two_framed = true;
            break;
          }
        }
      }
      backup_both_frames_ = two_framed ? (backup_both_frames_ + 1) : 0;
      const bool min_backed =
        backup_dist_m_ >= v53_backup_min_dist_m_ || (now_s - backup_start_s_) >= 1.35;
      if (min_backed && backup_both_frames_ >= 2) {
        backup_phase_ = BackupPhase::SETTLE;
        settle_start_s_ = now_s;
        votes_.clear();
        RCLCPP_INFO(get_logger(),
          "[v53-backup] both cards framed -> settle dist=%.2fm dt=%.2fs",
          backup_dist_m_, now_s - backup_start_s_);
      }
      return;
    }

    if (decision_locked_) {
      if (bias_pending_ || bias_active_ || now < turn_cooldown_until_ || now_s - last_locked_seen_ < 0.50) {
        return;
      }
      decision_locked_ = false;
    }
    votes_.erase(std::remove_if(votes_.begin(), votes_.end(),
      [&](const Vote & vote) {return now_s - vote.last_seen > digit_memory_seconds_;}),
      votes_.end());
    for (int slot = 0; slot < 2; ++slot) {
      for (size_t index = 0; index < 8; ++index) {
        if (!slot_cands[slot][index]) {
          continue;
        }
        const auto & candidate = *slot_cands[slot][index];
        const int digit = static_cast<int>(index) + 1;
        const double w_add = candidate.conf * candidate.conf * (candidate.y >= 0.70 ? 1.5 : 1.0);
        const auto vote = std::find_if(votes_.begin(), votes_.end(),
          [&](const Vote & row) {
            return row.digit == digit && std::abs(row.last.x - candidate.x) < 0.22;
          });
        if (vote == votes_.end()) {
          votes_.push_back(Vote{digit, slot, 1, w_add, candidate.conf, candidate, now_s});
        } else {
          const double dt_v = std::max(0.0, now_s - vote->last_seen);
          vote->score = vote->score * std::pow(0.5, dt_v / 0.6) + w_add;
          ++vote->count;
          vote->conf = std::max(vote->conf, candidate.conf);
          vote->last = candidate;
          vote->last_seen = now_s;
        }
      }
    }
    if (!stopped_at_yellow_) {
      decide_and_turn(now, candidates);
    }

    // V5.3：数字已逼近近距（y >= v53_backup_trigger_y_）但仍未形成清晰双牌锁定时，
    // 立即直线缓慢倒车 ~38 cm 再停稳重看两张牌，给足视野和侧移跑道确保完全压大不碰小！
    if (v53_digit_backup_enable_ &&
        !decision_locked_ &&
        !stopped_at_yellow_ &&
        backup_phase_ == BackupPhase::NONE &&
        now_s >= backup_cooldown_until_ &&
        std::abs(last_centroid_norm_x_ - 0.50) <= v53_backup_max_cx_err_)
    {
      const LiveDet * close_det = nullptr;
      for (const auto & ld : all_live) {
        if (ld.y >= v53_backup_trigger_y_ && ld.x >= 0.14 && ld.x <= 0.86) {
          if (!close_det || ld.y > close_det->y) {
            close_det = &ld;
          }
        }
      }
      if (close_det) {
        backup_phase_ = BackupPhase::REVERSE;
        backup_start_s_ = now_s;
        backup_dist_m_ = 0.0;
        backup_both_frames_ = 0;
        votes_.clear();
        RCLCPP_INFO(get_logger(),
          "[v53-backup] start reverse! close d%d@x=%.2f,y=%.2f cx=%.2f target=%.2fm",
          close_det->digit, close_det->x, close_det->y,
          last_centroid_norm_x_, v53_backup_dist_m_);
      }
    }
  }

  void decide_and_turn(
    const rclcpp::Time & now, const std::array<std::optional<Candidate>, 8> & candidates)
  {
    const double now_s = now.seconds();
    struct ScoredVote {
      double eff_score;
      const Vote * vote;
    };
    std::vector<ScoredVote> ready;
    for (const auto & vote : votes_) {
      const double age = now_s - vote.last_seen;
      if (age > 0.45) {
        continue;
      }
      const bool high_conf_close =
        (vote.count >= 2 && vote.conf >= 0.75 && vote.last.y >= 0.72);
      if (vote.count < digit_min_votes_ && !high_conf_close) {
        continue;
      }
      const double eff = vote.score * std::pow(0.5, age / 0.4);
      ready.push_back(ScoredVote{eff, &vote});
    }
    if (ready.size() < 2) {
      return;
    }

    // V3h14：按时间衰减 + 置信度平方加权分排序做空间槽位去重，
    // 让近距高置信度（如 4@0.92）迅速压过远处低置信度误判（如 8@0.54）。
    std::sort(ready.begin(), ready.end(), [](const ScoredVote & a, const ScoredVote & b) {
      if (std::abs(a.eff_score - b.eff_score) > 1e-6) {
        return a.eff_score > b.eff_score;
      }
      if (a.vote->count != b.vote->count) {
        return a.vote->count > b.vote->count;
      }
      return a.vote->conf > b.vote->conf;
    });
    std::vector<const Vote *> slots;
    for (const auto & sv : ready) {
      const Vote * v = sv.vote;
      bool same_slot = false;
      for (const Vote * kept : slots) {
        if (std::abs(v->last.x - kept->last.x) < 0.16 &&
          std::abs(v->last.y - kept->last.y) <= pair_max_separation_y_)
        {
          same_slot = true;
          break;
        }
      }
      if (!same_slot) {
        slots.push_back(v);
      }
    }
    if (slots.size() != 2) {
      return;
    }

    const auto & left = *slots[slots[0]->last.x <= slots[1]->last.x ? 0 : 1];
    const auto & right = *slots[slots[0]->last.x <= slots[1]->last.x ? 1 : 0];
    if (right.last.x - left.last.x < pair_min_separation_x_ ||
      std::abs(right.last.y - left.last.y) > pair_max_separation_y_ ||
      left.digit == right.digit)
    {
      return;
    }
    const auto & chosen =
      (digit_policy_ == "min" ? left.digit < right.digit : left.digit > right.digit) ? left : right;
    const auto & current = candidates[chosen.digit - 1];
    const bool recent_chosen = (now_s - chosen.last_seen) <= 0.20;
    if ((!current && !recent_chosen) ||
      (digit_policy_ == "fixed" && digit_fixed_ > 0 && chosen.digit != digit_fixed_))
    {
      return;
    }
    const double chosen_y = chosen.last.y;
    const double y_lower_max = std::max(0.92, last_centroid_norm_y_ + vote_y_tolerance_);
    if (chosen_y < last_centroid_norm_y_ - y_align_tolerance_ ||
      chosen_y > y_lower_max)
    {
      return;
    }
    // V5.3：清晰构图门控 —— 拒绝斜角出弯贴边/过远误锁（如 #2 000093.jpg x=0.91,y=0.48）
    if (v53_clean_lock_enable_) {
      const bool in_settle = (backup_phase_ == BackupPhase::SETTLE);
      if (left.last.x < v53_lock_min_x_ || right.last.x > v53_lock_max_x_) {
        return;
      }
      if (chosen_y < v53_lock_min_y_) {
        return;
      }
      if (!in_settle && std::abs(last_centroid_norm_x_ - 0.50) > v53_lock_max_cx_err_) {
        return;
      }
      // 若第一次看清时数字已经贴脸（> v53_backup_max_lock_y_）且尚未倒车过，先让倒车退开留足变道跑道
      if (v53_digit_backup_enable_ &&
          backup_phase_ == BackupPhase::NONE &&
          now_s >= backup_cooldown_until_ &&
          chosen_y > v53_backup_max_lock_y_ &&
          std::abs(last_centroid_norm_x_ - 0.50) <= v53_backup_max_cx_err_)
      {
        return;
      }
    }
    locked_digits_ = {left.digit, right.digit};
    last_locked_seen_ = now.seconds();
    decision_locked_ = true;
    homing_digit_ = chosen.digit;
    homing_x_ = current ? current->x : chosen.last.x;
    homing_y_ = chosen_y;
    homing_bot_ = current ? current->bot : chosen.last.bot;
    homing_seen_ = now.seconds();
    homing_passed_ = homing_bot_ >= 0.80;
    homing_tail_until_ = homing_passed_ ? (now.seconds() + v5_homing_tail_sec_) : -1e9;
    homing_bias_val_ = std::clamp(
      v5_homing_gain_ * (2.0 * (homing_x_ - 0.50)), -v5_homing_max_bias_, v5_homing_max_bias_);
    const double x_diff = chosen.last.x - (left.last.x + right.last.x) * 0.5;
    RCLCPP_INFO(get_logger(), "[digit pair lock] left=%d votes=%d right=%d votes=%d pick=%d",
      left.digit, left.count, right.digit, right.count, chosen.digit);
    trigger_turn(now, chosen, x_diff);
    votes_.clear();
  }

  void trigger_turn(const rclcpp::Time & now, const Vote & vote, double x_diff)
  {
    // 目标偏置模式：交给巡线闭环执行。
    if (use_lane_bias_) {
      bias_sign_ = (x_diff >= 0.0) ? 1.0 : -1.0;
      if (wait_after_yellow_) {
        bias_pending_ = true;
        pending_until_ = now.seconds() + 2.0;
        resume_travel_ = 0.0;
        pending_digit_ = vote.digit;
        RCLCPP_INFO(get_logger(), "[digit pending] pick=%d side=%s wait=%.2fm",
          vote.digit, x_diff < 0.0 ? "L" : "R", resume_distance_);
      } else {
        activate_bias(now, vote.digit);
      }
      return;
    }

    double yaw = std::clamp(
      turn_direction_sign_ * x_diff * yaw_gain_, -max_yaw_rate_, max_yaw_rate_);
    if (yaw == 0.0) {
      return;
    }
    double lin = turn_linear_;
    double dur = turn_duration_;

    // 按“目标转角”发脉冲，而不是按固定时长：
    // 2026-11-28 实测 x_diff=0.21 时 0.33rad/s×0.38s 只转 7°，换不到 8 那条道；
    // 而 x_diff=0.46 时 0.74rad/s×0.70s 转了 30°，直接甩出赛道。
    // 先定转多少度，再按当前角速度反算时长，大小偏差都得到一致的角度。
    if (turn_angle_deg_ > 0.0) {
      const double target_rad = std::clamp(turn_angle_deg_, 3.0, 45.0) * M_PI / 180.0;
      const double w = std::max(turn_min_yaw_speed_, std::abs(yaw));
      yaw = (yaw < 0.0) ? -w : w;
      dur = std::clamp(target_rad / w, 0.15, 1.20);
    }

    geometry_msgs::msg::Twist cmd;
    cmd.linear.x = lin;
    cmd.angular.z = yaw;

    turning_cmd_ = cmd;
    turning_end_time_ = now + rclcpp::Duration::from_seconds(dur);
    turn_cooldown_until_ = turning_end_time_ + rclcpp::Duration::from_seconds(turn_cooldown_);
    turning_ = true;

    RCLCPP_INFO(
      get_logger(),
      "[digit turn] pick:%d side:%s votes:%d conf:%.2f x_diff:%.2f (%s) dur:%.2fs lin:%.2f ang:%.2f",
      vote.digit, x_diff < 0.0 ? "L" : "R", vote.count, vote.conf, x_diff,
      "pair", dur, cmd.linear.x, cmd.angular.z);
  }

  void activate_bias(const rclcpp::Time & now, int digit)
  {
    bias_pending_ = false;
    wait_after_yellow_ = false;
    bias_until_ = now.seconds() + lane_bias_seconds_;
    bias_active_ = true;
    turn_cooldown_until_ = now + rclcpp::Duration::from_seconds(
      lane_bias_seconds_ + turn_cooldown_);
    RCLCPP_INFO(get_logger(), "[lane bias] pick:%d side:%s bias:%+.2f for %.1fs moved=%.3fm",
      digit, bias_sign_ < 0.0 ? "L" : "R", bias_sign_ * lane_bias_,
      lane_bias_seconds_, resume_travel_);
  }

  void on_timer()
  {
    // 目标偏置：持续以 20 Hz 发，直到超时后发一次 0 收尾。
    if (!enabled_ || stopped_at_yellow_) {
      return;
    }
    const auto now = this->now();
    const double now_s = now.seconds();

    // V5.3：数字倒车重看状态机（高优先级 /cmd_vel_detection，仍让位给黄线 /cmd_vel_stop）
    if (backup_phase_ == BackupPhase::REVERSE) {
      const double elapsed = now_s - backup_start_s_;
      if (backup_dist_m_ >= v53_backup_dist_m_ || elapsed >= v53_backup_max_sec_) {
        backup_phase_ = BackupPhase::SETTLE;
        settle_start_s_ = now_s;
        votes_.clear();
        RCLCPP_INFO(get_logger(),
          "[v53-backup] reverse complete -> settle dist=%.2fm dt=%.2fs",
          backup_dist_m_, elapsed);
        geometry_msgs::msg::Twist stop_cmd;
        cmd_pub_->publish(stop_cmd);
        return;
      }
      geometry_msgs::msg::Twist rev_cmd;
      rev_cmd.linear.x = std::min(0.0, v53_backup_speed_);
      rev_cmd.angular.z = 0.0;
      cmd_pub_->publish(rev_cmd);
      return;
    }
    if (backup_phase_ == BackupPhase::SETTLE) {
      const double settle_elapsed = now_s - settle_start_s_;
      if ((decision_locked_ && settle_elapsed >= 0.20) ||
          settle_elapsed >= v53_backup_settle_sec_)
      {
        backup_phase_ = BackupPhase::NONE;
        backup_cooldown_until_ = now_s + v53_backup_cooldown_sec_;
        RCLCPP_INFO(get_logger(),
          "[v53-backup] done! locked=%d pick=%d dist=%.2fm settle=%.2fs",
          static_cast<int>(decision_locked_), homing_digit_, backup_dist_m_, settle_elapsed);
        // 不再发 /cmd_vel_detection，0.12s 后 cmd_mux 自动无缝切回巡线 + 视觉制导
      } else {
        geometry_msgs::msg::Twist hold_cmd;
        cmd_pub_->publish(hold_cmd);
        return;
      }
    }

    if (bias_pending_) {
      if (now_s >= pending_until_) {
        RCLCPP_WARN(get_logger(), "[digit pending expired] pick=%d moved=%.3fm",
          pending_digit_, resume_travel_);
        bias_pending_ = false;
      } else if (resume_travel_ >= resume_distance_ && final_forward_ &&
        (now - final_cmd_time_).seconds() <= 0.25 && (now - odom_time_).seconds() <= 0.20)
      {
        activate_bias(now, pending_digit_);
      }
    }
    if (use_lane_bias_ && bias_active_) {
      std_msgs::msg::Float32 msg;
      if (v5_digit_homing_enable_ && homing_digit_ > 0) {
        const bool seen_fresh = (now_s - homing_seen_) <= 0.22;
        if (seen_fresh && now_s < bias_until_) {
          double pb = homing_bias_val_;
          if (std::abs(pb) < 0.04) {
            pb = 0.04 * bias_sign_;
          }
          msg.data = static_cast<float>(pb);
          bias_pub_->publish(msg);
        } else if (homing_passed_ && now_s < homing_tail_until_ && now_s < bias_until_) {
          double pb = std::clamp(0.55 * homing_bias_val_, -0.30, 0.30);
          if (std::abs(pb) < 0.04) {
            pb = 0.04 * bias_sign_;
          }
          msg.data = static_cast<float>(pb);
          bias_pub_->publish(msg);
        } else if (homing_passed_ && now_s >= homing_tail_until_) {
          msg.data = 0.0F;
          bias_pub_->publish(msg);
          bias_active_ = false;
          last_locked_seen_ = now_s;
          turn_cooldown_until_ = now + rclcpp::Duration::from_seconds(turn_cooldown_);
          RCLCPP_INFO(get_logger(), "[v5-homing] pick:%d covered & released", homing_digit_);
        } else if (now_s < bias_until_) {
          // V5.3：偶发 1~2 帧漏检时平滑保持上一有效制导偏置，不再跳变回固定 bias_sign_ 引起左右犹豫
          const double hold_pb = (std::abs(homing_bias_val_) >= 0.06) ?
            (0.85 * homing_bias_val_) : (bias_sign_ * lane_bias_);
          msg.data = static_cast<float>(hold_pb);
          bias_pub_->publish(msg);
        } else {
          msg.data = 0.0F;
          bias_pub_->publish(msg);
          bias_active_ = false;
        }
      } else {
        if (now_s < bias_until_) {
          msg.data = static_cast<float>(bias_sign_ * lane_bias_);
          bias_pub_->publish(msg);
        } else {
          msg.data = 0.0F;
          bias_pub_->publish(msg);
          bias_active_ = false;
        }
      }
    }

    if (!turning_) {
      return;
    }
    if (this->now() >= turning_end_time_) {
      turning_ = false;
      return;
    }
    cmd_pub_->publish(turning_cmd_);
  }

  // Params
  std::string detection_topic_;
  std::string state_topic_;
  std::string cmd_vel_topic_;
  std::string line_centroid_topic_;
  double conf_threshold_{kDefaultConfThreshold};
  int det_frame_width_{kDefaultDetFrameWidth};
  int det_frame_height_{kDefaultDetFrameHeight};
  double turn_cooldown_{kDefaultTurnCooldown};
  double turn_duration_{kDefaultTurnDuration};
  double turn_linear_{kDefaultTurnLinear};
  double yaw_gain_{kDefaultYawGain};
  double max_yaw_rate_{kDefaultMaxYaw};
  double y_align_tolerance_{kDefaultYAlignTolerance};
  double turn_direction_sign_{kDefaultTurnDirectionSign};
  double centroid_timeout_{kDefaultCentroidTimeout};

  // State
  bool turning_{false};
  geometry_msgs::msg::Twist turning_cmd_;
  rclcpp::Time turning_end_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time turn_cooldown_until_{0, 0, RCL_ROS_TIME};

  bool enabled_{false};
  bool stopped_at_yellow_{false};
  bool decision_locked_{false};
  std::array<int, 2> locked_digits_{};
  double last_locked_seen_{0.0};
  std::vector<Vote> votes_;
  std::string digit_policy_{"max"};
  int digit_fixed_{0};
  int digit_min_votes_{2};
  double digit_memory_seconds_{2.0};
  double vote_y_tolerance_{0.13};
  double pair_min_separation_x_{0.06};
  double pair_max_separation_y_{0.18};
  double turn_angle_deg_{16.0};
  double turn_min_yaw_speed_{0.35};

  // 目标偏置模式
  bool use_lane_bias_{true};
  double lane_bias_{0.15};
  double lane_bias_seconds_{1.5};
  bool bias_active_{false};
  bool bias_pending_{false};
  bool wait_after_yellow_{false};
  bool final_forward_{false};
  int pending_digit_{0};
  double resume_distance_{0.0};
  double resume_travel_{0.0};
  double pending_until_{0.0};
  rclcpp::Time final_cmd_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time odom_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr final_cmd_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  double bias_sign_{0.0};
  double bias_until_{0.0};
  // V5.0：数字中心闭环视觉制导参数与状态
  bool v5_digit_homing_enable_{true};
  double v5_homing_gain_{1.30};
  double v5_homing_max_bias_{0.78};
  double v5_homing_tail_sec_{0.42};
  int homing_digit_{0};
  double homing_x_{0.5};
  double homing_y_{0.5};
  double homing_bot_{0.0};
  double homing_seen_{-1e9};
  bool homing_passed_{false};
  double homing_tail_until_{-1e9};
  double homing_bias_val_{0.0};
  // V5.3：清晰构图门控 + 倒车重看参数与状态
  bool v53_clean_lock_enable_{true};
  double v53_lock_min_x_{0.08};
  double v53_lock_max_x_{0.88};
  double v53_lock_min_y_{0.52};
  double v53_lock_max_cx_err_{0.22};
  bool v53_digit_backup_enable_{true};
  double v53_backup_trigger_y_{0.64};
  double v53_backup_max_lock_y_{0.70};
  double v53_backup_max_cx_err_{0.26};
  double v53_backup_speed_{-0.16};
  double v53_backup_dist_m_{0.38};
  double v53_backup_min_dist_m_{0.22};
  double v53_backup_max_sec_{2.5};
  double v53_backup_settle_sec_{0.65};
  double v53_backup_cooldown_sec_{8.0};
  BackupPhase backup_phase_{BackupPhase::NONE};
  double backup_start_s_{-1e9};
  double settle_start_s_{-1e9};
  double backup_dist_m_{0.0};
  int backup_both_frames_{0};
  double backup_cooldown_until_{-1e9};
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr bias_pub_;

  // 路尽头右拐期间静默数字触发。
  rclcpp::Time corner_suppress_until_{0, 0, RCL_ROS_TIME};

  double last_centroid_norm_x_{0.5};
  double last_centroid_norm_y_{0.0};
  rclcpp::Time last_centroid_time_{0, 0, RCL_ROS_TIME};

  // ROS interfaces
  rclcpp::Subscription<ai_msgs::msg::PerceptionTargets>::SharedPtr detection_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr centroid_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr state_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr start_sub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::TimerBase::SharedPtr publish_timer_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<DetectionTurnController>());
  rclcpp::shutdown();
  return 0;
}
