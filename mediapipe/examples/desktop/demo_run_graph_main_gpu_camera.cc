// Copyright 2026
//
// A MediaPipe desktop GPU graph runner with configurable camera selection.
// This is intended for USB cameras like Intel RealSense D435i where the RGB
// stream is not necessarily exposed as camera index 0.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/absl_log.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/opencv_highgui_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/opencv_video_inc.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"
#include "mediapipe/gpu/gl_calculator_helper.h"
#include "mediapipe/gpu/gpu_buffer.h"
#include "mediapipe/gpu/gpu_shared_data_internal.h"
#include "mediapipe/util/resource_util.h"

constexpr char kInputStream[] = "input_video";
constexpr char kOutputStream[] = "output_video";
constexpr char kPoseWorldLandmarksStream[] = "pose_world_landmarks";
constexpr char kMultiHandWorldLandmarksStream[] = "multi_hand_world_landmarks";
constexpr char kLeftHandWorldLandmarksStream[] = "left_hand_world_landmarks";
constexpr char kRightHandWorldLandmarksStream[] = "right_hand_world_landmarks";
constexpr char kWindowName[] = "MediaPipe Holistic GPU";

ABSL_FLAG(std::string, calculator_graph_config_file, "",
          "Name of file containing text format CalculatorGraphConfig proto.");
ABSL_FLAG(std::string, input_video_path, "",
          "Full path of video to load. If not provided, open a camera.");
ABSL_FLAG(std::string, output_video_path, "",
          "Full path of where to save result (.mp4 only). If not provided, "
          "show result in a window.");
ABSL_FLAG(std::string, camera_pipeline, "",
          "OpenCV camera pipeline or device path to use when reading live "
          "video. If set, this takes precedence over camera_id.");
ABSL_FLAG(int, camera_id, 0, "OpenCV camera index to use when reading live video.");
ABSL_FLAG(int, camera_width, 960, "Requested live camera width.");
ABSL_FLAG(int, camera_height, 540, "Requested live camera height.");
ABSL_FLAG(int, camera_fps, 30, "Requested live camera FPS.");
ABSL_FLAG(bool, flip_horizontally, true,
          "Mirror live camera frames horizontally before inference.");
ABSL_FLAG(std::string, landmark_udp_host, "127.0.0.1",
          "Host for optional UDP streaming of world landmarks.");
ABSL_FLAG(int, landmark_udp_port, 0,
          "UDP port for optional world landmark JSON streaming. 0 disables "
          "streaming.");
ABSL_FLAG(int, landmark_udp_stride, 1,
          "Publish every N rendered frames when landmark UDP streaming is "
          "enabled.");

namespace {

std::atomic<bool> g_stop_requested(false);

void HandleStopSignal(int signal_number) {
  if (signal_number == SIGINT || signal_number == SIGTERM) {
    g_stop_requested.store(true, std::memory_order_relaxed);
  }
}

struct LandmarkSnapshot {
  bool has_pose_world_landmarks = false;
  bool has_multi_hand_world_landmarks = false;
  bool has_left_hand_world_landmarks = false;
  bool has_right_hand_world_landmarks = false;
  int64_t pose_world_timestamp_us = 0;
  int64_t multi_hand_world_timestamp_us = 0;
  int64_t left_hand_world_timestamp_us = 0;
  int64_t right_hand_world_timestamp_us = 0;
  mediapipe::LandmarkList pose_world_landmarks;
  std::vector<mediapipe::LandmarkList> multi_hand_world_landmarks;
  mediapipe::LandmarkList left_hand_world_landmarks;
  mediapipe::LandmarkList right_hand_world_landmarks;
};

struct LandmarkState {
  std::mutex mutex;
  LandmarkSnapshot latest;
};

class UdpSender {
 public:
  UdpSender(const std::string& host, const int port) {
    if (port <= 0) {
      return;
    }
    if (port > 65535) {
      ABSL_LOG(WARNING) << "Invalid landmark UDP port: " << port;
      return;
    }

    socket_fd_ = socket(AF_INET, SOCK_DGRAM, 0);
    if (socket_fd_ < 0) {
      ABSL_LOG(WARNING) << "Failed to create UDP socket: " << std::strerror(errno);
      return;
    }

    std::memset(&address_, 0, sizeof(address_));
    address_.sin_family = AF_INET;
    address_.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &address_.sin_addr) != 1) {
      ABSL_LOG(WARNING) << "Invalid landmark UDP host: " << host;
      close(socket_fd_);
      socket_fd_ = -1;
      return;
    }
    enabled_ = true;
  }

  UdpSender(const UdpSender&) = delete;
  UdpSender& operator=(const UdpSender&) = delete;

  ~UdpSender() {
    if (socket_fd_ >= 0) {
      close(socket_fd_);
    }
  }

  bool enabled() const { return enabled_; }

  void Send(const std::string& payload) const {
    if (!enabled_) {
      return;
    }
    const ssize_t sent =
        sendto(socket_fd_, payload.data(), payload.size(), 0,
               reinterpret_cast<const sockaddr*>(&address_), sizeof(address_));
    if (sent < 0) {
      ABSL_LOG(WARNING) << "Failed to send landmark UDP packet: "
                        << std::strerror(errno);
    }
  }

 private:
  int socket_fd_ = -1;
  sockaddr_in address_;
  bool enabled_ = false;
};

std::string StreamNameFromSpec(const std::string& stream_spec) {
  const size_t last_colon = stream_spec.rfind(':');
  return last_colon == std::string::npos ? stream_spec
                                         : stream_spec.substr(last_colon + 1);
}

bool HasGraphOutputStream(const mediapipe::CalculatorGraphConfig& config,
                          const std::string& stream_name) {
  for (const std::string& output_stream : config.output_stream()) {
    if (StreamNameFromSpec(output_stream) == stream_name) {
      return true;
    }
  }
  return false;
}

std::string BuildSourceLabel(const bool load_video, const cv::VideoCapture& capture) {
  if (load_video) {
    return absl::GetFlag(FLAGS_input_video_path);
  }
  const std::string camera_pipeline = absl::GetFlag(FLAGS_camera_pipeline);
  std::ostringstream stream;
  stream << "camera:"
         << (camera_pipeline.empty() ? std::to_string(absl::GetFlag(FLAGS_camera_id))
                                     : camera_pipeline)
         << " "
         << static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
         << static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT)) << "@"
         << std::fixed << std::setprecision(1) << capture.get(cv::CAP_PROP_FPS);
  return stream.str();
}

void DrawOverlay(cv::Mat& image, const std::string& source_label,
                 const double fps) {
  std::ostringstream fps_stream;
  fps_stream << "fps: " << std::fixed << std::setprecision(1) << fps;

  const std::string source_text = "source: " + source_label;
  const std::string fps_text = fps_stream.str();
  const cv::Point source_origin(16, 32);
  const cv::Point fps_origin(16, 64);
  const int font_face = cv::FONT_HERSHEY_SIMPLEX;
  const double font_scale = 0.75;
  const int thickness = 2;
  const cv::Scalar outline_color(24, 24, 24);
  const cv::Scalar text_color(245, 245, 245);

  cv::putText(image, source_text, source_origin, font_face, font_scale,
              outline_color, thickness + 2, cv::LINE_AA);
  cv::putText(image, source_text, source_origin, font_face, font_scale,
              text_color, thickness, cv::LINE_AA);
  cv::putText(image, fps_text, fps_origin, font_face, font_scale, outline_color,
              thickness + 2, cv::LINE_AA);
  cv::putText(image, fps_text, fps_origin, font_face, font_scale, text_color,
              thickness, cv::LINE_AA);
}

bool IsFreshLandmarkPacket(const bool has_landmarks,
                           const int64_t landmark_timestamp_us,
                           const int64_t frame_timestamp_us) {
  if (!has_landmarks) {
    return false;
  }
  if (landmark_timestamp_us <= 0 || frame_timestamp_us <= 0) {
    return true;
  }
  const int64_t delta_us =
      landmark_timestamp_us > frame_timestamp_us
          ? landmark_timestamp_us - frame_timestamp_us
          : frame_timestamp_us - landmark_timestamp_us;
  return delta_us <= 500000;
}

std::vector<std::pair<std::string, const mediapipe::LandmarkList*>>
GetFreshHandWorldLandmarks(const LandmarkSnapshot& snapshot,
                           const int64_t frame_timestamp_us) {
  std::vector<std::pair<std::string, const mediapipe::LandmarkList*>> hands;
  if (IsFreshLandmarkPacket(snapshot.has_multi_hand_world_landmarks,
                            snapshot.multi_hand_world_timestamp_us,
                            frame_timestamp_us)) {
    for (int i = 0; i < static_cast<int>(snapshot.multi_hand_world_landmarks.size());
         ++i) {
      hands.push_back({"hand_" + std::to_string(i),
                       &snapshot.multi_hand_world_landmarks[i]});
    }
  }
  if (IsFreshLandmarkPacket(snapshot.has_left_hand_world_landmarks,
                            snapshot.left_hand_world_timestamp_us,
                            frame_timestamp_us)) {
    hands.push_back({"left_hand", &snapshot.left_hand_world_landmarks});
  }
  if (IsFreshLandmarkPacket(snapshot.has_right_hand_world_landmarks,
                            snapshot.right_hand_world_timestamp_us,
                            frame_timestamp_us)) {
    hands.push_back({"right_hand", &snapshot.right_hand_world_landmarks});
  }
  return hands;
}

void AppendLandmarkListJson(std::ostringstream& stream,
                            const mediapipe::LandmarkList& landmarks) {
  stream << "[";
  for (int i = 0; i < landmarks.landmark_size(); ++i) {
    const mediapipe::Landmark& landmark = landmarks.landmark(i);
    if (i > 0) {
      stream << ",";
    }
    stream << "[" << landmark.x() << "," << landmark.y() << ","
           << landmark.z() << "]";
  }
  stream << "]";
}

std::string BuildLandmarkJson(const LandmarkSnapshot& snapshot,
                              const int64_t frame_timestamp_us) {
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(6);
  stream << "{\"schema\":\"mediapipe_world_landmarks_v1\","
         << "\"timestamp_us\":" << frame_timestamp_us << ","
         << "\"note\":\"MediaPipe world landmarks, not D435i camera coordinates\","
         << "\"pose_world\":";

  if (IsFreshLandmarkPacket(snapshot.has_pose_world_landmarks,
                            snapshot.pose_world_timestamp_us,
                            frame_timestamp_us)) {
    AppendLandmarkListJson(stream, snapshot.pose_world_landmarks);
  } else {
    stream << "[]";
  }

  stream << ",\"hands_world\":[";
  const auto hands = GetFreshHandWorldLandmarks(snapshot, frame_timestamp_us);
  for (int i = 0; i < static_cast<int>(hands.size()); ++i) {
    if (i > 0) {
      stream << ",";
    }
    stream << "{\"label\":\"" << hands[i].first << "\",\"points\":";
    AppendLandmarkListJson(stream, *hands[i].second);
    stream << "}";
  }
  stream << "]}";
  return stream.str();
}

}  // namespace

absl::Status RunMPPGraph() {
  std::string calculator_graph_config_contents;
  MP_RETURN_IF_ERROR(mediapipe::file::GetContents(
      absl::GetFlag(FLAGS_calculator_graph_config_file),
      &calculator_graph_config_contents));

  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          calculator_graph_config_contents);

  mediapipe::CalculatorGraph graph;
  MP_RETURN_IF_ERROR(graph.Initialize(config));

  MP_ASSIGN_OR_RETURN(auto gpu_resources, mediapipe::GpuResources::Create());
  MP_RETURN_IF_ERROR(graph.SetGpuResources(std::move(gpu_resources)));
  mediapipe::GlCalculatorHelper gpu_helper;
  gpu_helper.InitializeForTest(graph.GetGpuResources().get());

  LandmarkState landmark_state;
  const int landmark_udp_port = absl::GetFlag(FLAGS_landmark_udp_port);
  const int landmark_udp_stride =
      std::max(1, absl::GetFlag(FLAGS_landmark_udp_stride));
  UdpSender landmark_udp_sender(absl::GetFlag(FLAGS_landmark_udp_host),
                                landmark_udp_port);
  const bool need_world_landmarks = landmark_udp_sender.enabled();
  if (landmark_udp_sender.enabled()) {
    ABSL_LOG(INFO) << "Streaming MediaPipe world landmarks over UDP to "
                   << absl::GetFlag(FLAGS_landmark_udp_host) << ":"
                   << landmark_udp_port << " every " << landmark_udp_stride
                   << " rendered frame(s).";
  }

  if (need_world_landmarks) {
    if (HasGraphOutputStream(config, kPoseWorldLandmarksStream)) {
      MP_RETURN_IF_ERROR(graph.ObserveOutputStream(
          kPoseWorldLandmarksStream,
          [&landmark_state](const mediapipe::Packet& packet) -> absl::Status {
            std::lock_guard<std::mutex> lock(landmark_state.mutex);
            landmark_state.latest.pose_world_landmarks =
                packet.Get<mediapipe::LandmarkList>();
            landmark_state.latest.pose_world_timestamp_us =
                packet.Timestamp().Value();
            landmark_state.latest.has_pose_world_landmarks = true;
            return absl::OkStatus();
          }));
    } else {
      ABSL_LOG(WARNING) << "Landmark UDP enabled, but graph has no output stream: "
                        << kPoseWorldLandmarksStream;
    }

    if (HasGraphOutputStream(config, kMultiHandWorldLandmarksStream)) {
      MP_RETURN_IF_ERROR(graph.ObserveOutputStream(
          kMultiHandWorldLandmarksStream,
          [&landmark_state](const mediapipe::Packet& packet) -> absl::Status {
            std::lock_guard<std::mutex> lock(landmark_state.mutex);
            landmark_state.latest.multi_hand_world_landmarks =
                packet.Get<std::vector<mediapipe::LandmarkList>>();
            landmark_state.latest.multi_hand_world_timestamp_us =
                packet.Timestamp().Value();
            landmark_state.latest.has_multi_hand_world_landmarks = true;
            return absl::OkStatus();
          }));
    } else {
      ABSL_LOG(INFO) << "Graph has no output stream: "
                        << kMultiHandWorldLandmarksStream;
    }

    if (HasGraphOutputStream(config, kLeftHandWorldLandmarksStream)) {
      MP_RETURN_IF_ERROR(graph.ObserveOutputStream(
          kLeftHandWorldLandmarksStream,
          [&landmark_state](const mediapipe::Packet& packet) -> absl::Status {
            std::lock_guard<std::mutex> lock(landmark_state.mutex);
            landmark_state.latest.left_hand_world_landmarks =
                packet.Get<mediapipe::LandmarkList>();
            landmark_state.latest.left_hand_world_timestamp_us =
                packet.Timestamp().Value();
            landmark_state.latest.has_left_hand_world_landmarks = true;
            return absl::OkStatus();
          }));
    }

    if (HasGraphOutputStream(config, kRightHandWorldLandmarksStream)) {
      MP_RETURN_IF_ERROR(graph.ObserveOutputStream(
          kRightHandWorldLandmarksStream,
          [&landmark_state](const mediapipe::Packet& packet) -> absl::Status {
            std::lock_guard<std::mutex> lock(landmark_state.mutex);
            landmark_state.latest.right_hand_world_landmarks =
                packet.Get<mediapipe::LandmarkList>();
            landmark_state.latest.right_hand_world_timestamp_us =
                packet.Timestamp().Value();
            landmark_state.latest.has_right_hand_world_landmarks = true;
            return absl::OkStatus();
          }));
    }
  }

  cv::VideoCapture capture;
  const bool load_video = !absl::GetFlag(FLAGS_input_video_path).empty();
  if (load_video) {
    ABSL_LOG(INFO) << "Opening video file: "
                   << absl::GetFlag(FLAGS_input_video_path);
    capture.open(absl::GetFlag(FLAGS_input_video_path));
  } else {
    const std::string camera_pipeline = absl::GetFlag(FLAGS_camera_pipeline);
    if (!camera_pipeline.empty()) {
      ABSL_LOG(INFO) << "Opening camera pipeline: " << camera_pipeline;
      capture.open(camera_pipeline, cv::CAP_GSTREAMER);
    } else {
      const int camera_id = absl::GetFlag(FLAGS_camera_id);
      ABSL_LOG(INFO) << "Opening camera index " << camera_id;
      capture.open(camera_id);
    }
  }
  RET_CHECK(capture.isOpened()) << "Failed to open input stream.";

  if (!load_video) {
    capture.set(cv::CAP_PROP_FRAME_WIDTH, absl::GetFlag(FLAGS_camera_width));
    capture.set(cv::CAP_PROP_FRAME_HEIGHT, absl::GetFlag(FLAGS_camera_height));
    capture.set(cv::CAP_PROP_FPS, absl::GetFlag(FLAGS_camera_fps));

    ABSL_LOG(INFO) << "Camera request: " << absl::GetFlag(FLAGS_camera_width)
                   << "x" << absl::GetFlag(FLAGS_camera_height) << "@"
                   << absl::GetFlag(FLAGS_camera_fps);
    ABSL_LOG(INFO) << "Camera actual: " << capture.get(cv::CAP_PROP_FRAME_WIDTH)
                   << "x" << capture.get(cv::CAP_PROP_FRAME_HEIGHT) << "@"
                   << capture.get(cv::CAP_PROP_FPS);
  }

  cv::VideoWriter writer;
  const bool save_video = !absl::GetFlag(FLAGS_output_video_path).empty();
  const std::string source_label = BuildSourceLabel(load_video, capture);
  int64 last_frame_tick = cv::getTickCount();
  double measured_fps = 0.0;
  if (!save_video) {
    cv::namedWindow(kWindowName, /*flags=*/1);
  }

  MP_ASSIGN_OR_RETURN(mediapipe::OutputStreamPoller poller,
                      graph.AddOutputStreamPoller(kOutputStream));
  MP_RETURN_IF_ERROR(graph.StartRun({}));

  bool grab_frames = true;
  int64_t rendered_frame_count = 0;
  while (grab_frames && !g_stop_requested.load(std::memory_order_relaxed)) {
    cv::Mat camera_frame_raw;
    capture >> camera_frame_raw;
    if (camera_frame_raw.empty()) {
      if (!load_video) {
        if (g_stop_requested.load(std::memory_order_relaxed)) {
          break;
        }
        ABSL_LOG(INFO) << "Ignoring empty live frame.";
        continue;
      }
      ABSL_LOG(INFO) << "End of video reached.";
      break;
    }

    cv::Mat camera_frame;
    cv::cvtColor(camera_frame_raw, camera_frame, cv::COLOR_BGR2RGBA);
    if (!load_video && absl::GetFlag(FLAGS_flip_horizontally)) {
      cv::flip(camera_frame, camera_frame, /*flipCode=*/1);
    }

    auto input_frame = absl::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGBA, camera_frame.cols, camera_frame.rows,
        mediapipe::ImageFrame::kGlDefaultAlignmentBoundary);
    cv::Mat input_frame_mat = mediapipe::formats::MatView(input_frame.get());
    camera_frame.copyTo(input_frame_mat);

    const size_t frame_timestamp_us =
        static_cast<size_t>((static_cast<double>(cv::getTickCount()) /
                             static_cast<double>(cv::getTickFrequency())) *
                            1e6);

    MP_RETURN_IF_ERROR(
        gpu_helper.RunInGlContext([&input_frame, &graph, &gpu_helper,
                                   frame_timestamp_us]() -> absl::Status {
          auto texture = gpu_helper.CreateSourceTexture(*input_frame.get());
          auto gpu_frame = texture.GetFrame<mediapipe::GpuBuffer>();
          glFlush();
          texture.Release();
          MP_RETURN_IF_ERROR(graph.AddPacketToInputStream(
              kInputStream, mediapipe::Adopt(gpu_frame.release())
                                .At(mediapipe::Timestamp(frame_timestamp_us))));
          return absl::OkStatus();
        }));

    mediapipe::Packet packet;
    if (!poller.Next(&packet)) break;
    if (g_stop_requested.load(std::memory_order_relaxed)) {
      break;
    }

    std::unique_ptr<mediapipe::ImageFrame> output_frame;
    MP_RETURN_IF_ERROR(gpu_helper.RunInGlContext(
        [&packet, &output_frame, &gpu_helper]() -> absl::Status {
          const auto& gpu_frame = packet.Get<mediapipe::GpuBuffer>();
          auto texture = gpu_helper.CreateSourceTexture(gpu_frame);
          output_frame = absl::make_unique<mediapipe::ImageFrame>(
              mediapipe::ImageFormatForGpuBufferFormat(gpu_frame.format()),
              gpu_frame.width(), gpu_frame.height(),
              mediapipe::ImageFrame::kGlDefaultAlignmentBoundary);
          gpu_helper.BindFramebuffer(texture);
          const auto info = mediapipe::GlTextureInfoForGpuBufferFormat(
              gpu_frame.format(), 0, gpu_helper.GetGlVersion());
          glReadPixels(0, 0, texture.width(), texture.height(), info.gl_format,
                       info.gl_type, output_frame->MutablePixelData());
          glFlush();
          texture.Release();
          return absl::OkStatus();
        }));

    cv::Mat output_frame_mat = mediapipe::formats::MatView(output_frame.get());
    if (output_frame_mat.channels() == 4) {
      cv::cvtColor(output_frame_mat, output_frame_mat, cv::COLOR_RGBA2BGR);
    } else {
      cv::cvtColor(output_frame_mat, output_frame_mat, cv::COLOR_RGB2BGR);
    }

    const int64 current_tick = cv::getTickCount();
    const double elapsed_seconds =
        static_cast<double>(current_tick - last_frame_tick) /
        cv::getTickFrequency();
    if (elapsed_seconds > 0.0) {
      measured_fps = 1.0 / elapsed_seconds;
    }
    last_frame_tick = current_tick;
    DrawOverlay(output_frame_mat, source_label, measured_fps);
    ++rendered_frame_count;
    if (need_world_landmarks) {
      LandmarkSnapshot snapshot;
      {
        std::lock_guard<std::mutex> lock(landmark_state.mutex);
        snapshot = landmark_state.latest;
      }
      const int64_t output_timestamp_us = packet.Timestamp().Value();
      if (landmark_udp_sender.enabled() &&
          rendered_frame_count % landmark_udp_stride == 0) {
        landmark_udp_sender.Send(BuildLandmarkJson(snapshot, output_timestamp_us));
      }
    }

    if (save_video) {
      if (!writer.isOpened()) {
        const double fps =
            load_video ? capture.get(cv::CAP_PROP_FPS)
                       : static_cast<double>(absl::GetFlag(FLAGS_camera_fps));
        writer.open(absl::GetFlag(FLAGS_output_video_path),
                    mediapipe::fourcc('a', 'v', 'c', '1'), fps,
                    output_frame_mat.size());
        RET_CHECK(writer.isOpened()) << "Failed to open output video writer.";
      }
      writer.write(output_frame_mat);
    } else {
      cv::imshow(kWindowName, output_frame_mat);
      const int pressed_key = cv::waitKey(5);
      if (pressed_key == 27 || pressed_key == 'q' || pressed_key == 'Q') {
        grab_frames = false;
      }
    }
  }

  if (g_stop_requested.load(std::memory_order_relaxed)) {
    ABSL_LOG(INFO) << "Stop requested. Finalizing output video.";
  }
  if (writer.isOpened()) writer.release();
  MP_RETURN_IF_ERROR(graph.CloseInputStream(kInputStream));
  return graph.WaitUntilDone();
}

int main(int argc, char** argv) {
  std::signal(SIGINT, HandleStopSignal);
  std::signal(SIGTERM, HandleStopSignal);
  google::InitGoogleLogging(argv[0]);
  absl::ParseCommandLine(argc, argv);
  absl::Status run_status = RunMPPGraph();
  if (!run_status.ok()) {
    ABSL_LOG(ERROR) << "Failed to run the graph: " << run_status.message();
    return EXIT_FAILURE;
  }
  ABSL_LOG(INFO) << "Success!";
  return EXIT_SUCCESS;
}
