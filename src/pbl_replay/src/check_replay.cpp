// Synchronized, frame-by-frame replay through the installed ROS yolo_node.
// A shared executor also works on hosts without a multicast interface.
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <thread>
#include <vector>

#include "lifecycle_msgs/msg/state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp/serialization.hpp"
#include "rosbag2_cpp/reader.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2_msgs/msg/tf_message.hpp"
#include "yolo_msgs/msg/detection_array.hpp"
#include "yolo_ros/node/yolo_node.hpp"
#include "yolo_ros/engine/ort_compat.hpp"

using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using Detections = yolo_msgs::msg::DetectionArray;
using Transform = tf2_msgs::msg::TFMessage;
using State = lifecycle_msgs::msg::State;
using namespace std::chrono_literals;

const std::string kRGB = "/pbl/source_camera/color/image_rect";
const std::string kDepth = "/pbl/source_camera/aligned_depth_to_color/image_raw";
const std::string kInfo = "/pbl/source_camera/color/camera_info";
const std::array<std::string, 3> classes = {"B", "C", "H"};

void verify_model(const std::string &path) {
  if (std::filesystem::path(path).extension() != ".onnx" || !std::filesystem::is_regular_file(path)) {
    throw std::runtime_error("Replay requires a local B/C/H segmentation ONNX");
  }
  // Inspect the graph itself, including on an all-empty bag. This session only
  // reads metadata; the installed yolo_node still performs every inference.
  Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "pbl_shape_contract");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
  Ort::Session session(environment, path.c_str(), options);
  const auto metadata = session.GetModelMetadata();
  auto names = yolo_ros::engine::compat::lookup_metadata(metadata, "names");
  const auto task = yolo_ros::engine::compat::lookup_metadata(metadata, "task");
  std::string normalized;
  if (names) {
    for (const unsigned char character : *names) {
      if (!std::isspace(character)) normalized += character == '"' ? '\'' : char(character);
    }
  }
  if (normalized != "{0:'B',1:'C',2:'H'}" || !task || *task != "segment") {
    throw std::runtime_error("Expected explicit ONNX classes 0:B, 1:C, 2:H and task=segment; legacy 13-asset checkpoints require retraining");
  }
}

template <typename T> T decode(const rosbag2_storage::SerializedBagMessage &record) {
  T message;
  rclcpp::SerializedMessage serialized(*record.serialized_data);
  rclcpp::Serialization<T>().deserialize_message(&serialized, &message);
  return message;
}

struct Frame {
  std::optional<Image> rgb, depth;
  std::optional<Info> info;
};

void verify_frame(const Frame &frame, int64_t timestamp) {
  if (!frame.rgb || !frame.depth || !frame.info) {
    throw std::runtime_error("Incomplete RGB-D/CameraInfo frame");
  }
  const auto &rgb = *frame.rgb;
  const auto &depth = *frame.depth;
  const auto &info = *frame.info;
  if (rclcpp::Time(rgb.header.stamp).nanoseconds() != timestamp ||
      rgb.header != depth.header || rgb.header != info.header || rgb.width != depth.width ||
      rgb.height != depth.height || rgb.width != info.width || rgb.height != info.height ||
      rgb.encoding != "rgb8" || depth.encoding != "32FC1" || !(info.k[0] > 0 && info.k[4] > 0) ||
      rgb.step != rgb.width * 3 || depth.step != depth.width * 4 ||
      rgb.data.size() != size_t(rgb.height) * rgb.step ||
      depth.data.size() != size_t(depth.height) * depth.step) {
    throw std::runtime_error("Replay frame violates the rectified RGB-D contract");
  }
}

void run(const std::string &bag, const std::string &params, std::ostream *receipts) {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "-r", "__ns:=/yolo", "--params-file", params});
  auto yolo = std::make_shared<yolo_ros::node::YoloNode>(options);
  if (yolo->configure().id() != State::PRIMARY_STATE_INACTIVE) {
    throw std::runtime_error("yolo_node could not configure the local segmentation model");
  }
  verify_model(yolo->get_parameter("detection.model.path").as_string());
  if (yolo->activate().id() != State::PRIMARY_STATE_ACTIVE) {
    throw std::runtime_error("yolo_node could not load and activate the local segmentation model");
  }
  auto replay = std::make_shared<rclcpp::Node>("pbl_replay_check");
  auto rgb = replay->create_publisher<Image>(kRGB, 2);
  auto depth = replay->create_publisher<Image>(kDepth, 2);
  auto info = replay->create_publisher<Info>(kInfo, 2);
  auto tf = replay->create_publisher<Transform>("/tf", 10);
  std::optional<Detections> received;
  auto sub = replay->create_subscription<Detections>("/yolo/cam0/detections", 10,
      [&](Detections::ConstSharedPtr msg) { received = *msg; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(yolo->get_node_base_interface());
  executor.add_node(replay);
  const auto wait = [&](auto predicate) {
    auto deadline = std::chrono::steady_clock::now() + 20s;
    while (rclcpp::ok() && !predicate() && std::chrono::steady_clock::now() < deadline) {
      executor.spin_some();
      std::this_thread::sleep_for(2ms);
    }
    if (!predicate()) throw std::runtime_error("Timed out waiting for replay endpoints or detections");
  };
  wait([&] { return rgb->get_subscription_count() && depth->get_subscription_count() &&
                    info->get_subscription_count() && sub->get_publisher_count(); });
  rosbag2_cpp::Reader reader;
  reader.open(bag);
  Frame frame;
  std::optional<int64_t> stamp;
  size_t num_frames = 0, instances = 0, masks = 0;
  const auto flush = [&] {
    if (!stamp) return;
    verify_frame(frame, *stamp);
    received.reset();
    info->publish(*frame.info);
    depth->publish(*frame.depth);
    rgb->publish(*frame.rgb);
    wait([&] { return received.has_value(); });
    if (received->header != frame.rgb->header) throw std::runtime_error("Detection header mismatch");
    for (const auto &d : received->detections) {
      if (d.class_id < 0 || size_t(d.class_id) >= classes.size() || classes[d.class_id] != d.class_name ||
          !std::isfinite(d.score) || d.score < 0 || d.score > 1 ||
          !(d.bbox.size.x > 0 && d.bbox.size.y > 0)) {
        throw std::runtime_error("Invalid YOLO detection: explicit 0:B, 1:C, 2:H class names and valid confidence/bbox required");
      }
      if (!d.mask.data.empty()) {
        if (d.mask.width != int(frame.rgb->width) || d.mask.height != int(frame.rgb->height)) {
          throw std::runtime_error("Mask dimensions do not match RGB");
        }
        ++masks;
      }
      ++instances;
    }
    if (receipts) {
      *receipts << "---\n" << yolo_msgs::msg::to_yaml(*received) << "\n";
      if (!*receipts) throw std::runtime_error("Cannot write ROS receipts");
    }
    ++num_frames;
    frame = Frame{};
  };
  while (reader.has_next()) {
    auto rec = reader.read_next();
    if (rec->topic_name == "/tf") {
      tf->publish(decode<Transform>(*rec));
      continue;
    }
    if (rec->topic_name != kRGB && rec->topic_name != kDepth && rec->topic_name != kInfo) continue;
    if (stamp && *stamp != rec->time_stamp) flush();
    stamp = rec->time_stamp;
    if (rec->topic_name == kRGB) frame.rgb = decode<Image>(*rec);
    if (rec->topic_name == kDepth) frame.depth = decode<Image>(*rec);
    if (rec->topic_name == kInfo) frame.info = decode<Info>(*rec);
  }
  flush();
  if (!num_frames) throw std::runtime_error("Bag contained no RGB-D frames");
  yolo->deactivate();
  yolo->cleanup();
  std::cout << "class_schema: robot1-shape-v1\nros_detection_arrays: " << num_frames << "\npredicted_instances: "
            << instances << "\nnonempty_masks: " << masks << std::endl;
}

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage: check_replay BAG_DIRECTORY YOLO_PARAMS_YAML [DETECTIONS.yaml]\n";
    return 2;
  }
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    std::ofstream output;
    if (argc == 4) {
      const auto extension = std::filesystem::path(argv[3]).extension().string();
      if (extension != ".yaml" && extension != ".yml") {
        throw std::runtime_error("Receipt output must use .yaml or .yml");
      }
      output.open(argv[3]);
      if (!output) throw std::runtime_error("Cannot open receipt file");
    }
    run(argv[1], argv[2], argc == 4 ? &output : nullptr);
  }
  catch (const std::exception &e) { std::cerr << e.what() << std::endl; status = 1; }
  rclcpp::shutdown();
  return status;
}
