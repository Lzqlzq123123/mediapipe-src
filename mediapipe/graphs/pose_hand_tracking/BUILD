# Copyright 2026

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load(
    "//mediapipe/framework/tool:mediapipe_graph.bzl",
    "mediapipe_binary_graph",
)

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

cc_library(
    name = "pose_hand_tracking_gpu_deps",
    deps = [
        "//mediapipe/calculators/core:constant_side_packet_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/image:image_properties_calculator",
        "//mediapipe/calculators/util:annotation_overlay_calculator",
        "//mediapipe/graphs/hand_tracking/subgraphs:hand_renderer_gpu",
        "//mediapipe/graphs/pose_tracking/subgraphs:pose_landmarks_to_render_data",
        "//mediapipe/modules/hand_landmark:hand_landmark_tracking_gpu",
        "//mediapipe/modules/pose_landmark:pose_landmark_gpu",
    ],
)

mediapipe_binary_graph(
    name = "pose_hand_tracking_gpu",
    graph = "pose_hand_tracking_gpu.pbtxt",
    output_name = "pose_hand_tracking_gpu.binarypb",
    deps = [":pose_hand_tracking_gpu_deps"],
)
