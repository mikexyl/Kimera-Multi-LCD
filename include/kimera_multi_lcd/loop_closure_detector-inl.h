#pragma once

/*
 * Copyright Notes
 *
 * Authors: Yun Chang (yunchang@mit.edu) Yulun Tian (yulun@mit.edu)
 */

#include <glog/logging.h>
#include <spdlog/fmt/fmt.h>

#include <unistd.h>

#include <cassert>
#include <cstdlib>
#include <mutex>
#include <fstream>
#include <iostream>
#include <memory>
#include <opengv/absolute_pose/CentralAbsoluteAdapter.hpp>
#include <opengv/point_cloud/PointCloudAdapter.hpp>
#include <opengv/relative_pose/CentralRelativeAdapter.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>
#include <opengv/sac_problems/point_cloud/PointCloudSacProblem.hpp>
#include <opengv/sac_problems/relative_pose/CentralRelativePoseSacProblem.hpp>
#include <string>
#include <utility>
#include <vector>

#include "kimera_multi_lcd/loop_closure_detector.h"
#include "kimera_multi_lcd/sim3_utils.h"

using RansacProblem =
    opengv::sac_problems::relative_pose::CentralRelativePoseSacProblem;
using Adapter = opengv::relative_pose::CentralRelativeAdapter;
using AdapterStereo = opengv::point_cloud::PointCloudAdapter;
using RansacProblemStereo = opengv::sac_problems::point_cloud::PointCloudSacProblem;
using ProblemPnP = opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
using AdapterPnp = opengv::absolute_pose::CentralAbsoluteAdapter;

namespace kimera_multi_lcd {

namespace ransac_dump {
// Opt-in dump of RANSAC inputs for offline benchmarking. When the environment
// variable SBSLAM_RANSAC_DUMP is set, each monocular and PnP RANSAC call
// appends one binary record to "$SBSLAM_RANSAC_DUMP.<pid>.bin".
inline std::ofstream* stream() {
  static std::mutex mutex;
  static std::unique_ptr<std::ofstream> file;
  static bool initialized = false;
  std::lock_guard<std::mutex> lock(mutex);
  if (!initialized) {
    initialized = true;
    const char* prefix = std::getenv("SBSLAM_RANSAC_DUMP");
    if (prefix != nullptr && prefix[0] != '\0') {
      const std::string path =
          std::string(prefix) + "." + std::to_string(::getpid()) + ".bin";
      file = std::make_unique<std::ofstream>(path, std::ios::binary);
      if (!file->is_open()) {
        LOG(ERROR) << "Could not open RANSAC dump " << path;
        file.reset();
      }
    }
  }
  return file.get();
}

template <typename T>
inline void put(std::ofstream* out, const T& value) {
  out->write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename Vector>
inline void putVec3(std::ofstream* out, const Vector& v) {
  for (int i = 0; i < 3; ++i) put<double>(out, v[i]);
}
}  // namespace ransac_dump

// Template implementations
template <typename Database, typename FeatureDetector, typename FeatureMatcher>
LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::LoopClosureDetector()
    : lcd_tp_wrapper_(nullptr) {
  // Track stats
  total_global_desc_matches_ = 0;
  total_geom_verifications_mono_ = 0;
  total_geometric_verifications_ = 0;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::~LoopClosureDetector() {
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
bool LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::globalDescExists(
    const kimera_multi_lcd::RobotPoseId& id) const {
  RobotId robot_id = id.first;
  PoseId pose_id = id.second;
  if (global_descs_.find(robot_id) != global_descs_.end() &&
      global_descs_.at(robot_id).find(pose_id) != global_descs_.at(robot_id).end()) {
    return true;
  }
  return false;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
int LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::
    numGlobalDescsForRobot(RobotId robot_id) const {
  if (global_descs_.find(robot_id) != global_descs_.end()) {
    return global_descs_.at(robot_id).size();
  }
  return 0;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
int LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::
    latestPoseIdWithGlobalDesc(RobotId robot_id) const {
  if (numGlobalDescsForRobot(robot_id) == 0) {
    return -1;
  }
  return global_desc_latest_pose_id_.at(robot_id);
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
bool LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::
    findPreviousGlobalDesc(const RobotPoseId& id,
                           int window,
                           GlobalDesc* previous_bow) {
  CHECK_GE(window, 1);
  RobotId robot_id = id.first;
  PoseId pose_id = id.second;
  for (size_t i = 1; i <= static_cast<size_t>(window); ++i) {
    if (i > pose_id) break;
    RobotPoseId prev_id(robot_id, pose_id - i);
    if (globalDescExists(prev_id)) {
      if (previous_bow) {
        *previous_bow = getGlobalDesc(prev_id);
      }
      return true;
    }
  }
  return false;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
typename LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::GlobalDesc
LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::getGlobalDesc(
    const kimera_multi_lcd::RobotPoseId& id) const {
  CHECK(globalDescExists(id));
  RobotId robot_id = id.first;
  PoseId pose_id = id.second;
  return global_descs_.at(robot_id).at(pose_id);
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
typename LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::PoseGlobalDesc
LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::getGlobalDescs(
    const RobotId& robot_id) const {
  if (!global_descs_.count(robot_id)) {
    return PoseGlobalDesc();
  }
  return global_descs_.at(robot_id);
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
VLCFrame LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::getVLCFrame(
    const kimera_multi_lcd::RobotPoseId& id) const {
  CHECK(frameExists(id));
  return vlc_frames_.at(id);
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
std::map<PoseId, VLCFrame>
LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::getVLCFrames(
    const RobotId& robot_id) const {
  std::map<PoseId, VLCFrame> vlc_frames;
  for (const auto& robot_pose_id_vlc : vlc_frames_) {
    if (robot_pose_id_vlc.first.first == robot_id) {
      vlc_frames[robot_pose_id_vlc.first.second] = robot_pose_id_vlc.second;
    }
  }
  return vlc_frames;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
bool LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::detectLoop(
    const RobotPoseId& vertex_query,
    const GlobalDesc& bow_vector_query,
    std::vector<RobotPoseId>* vertex_matches,
    std::vector<double>* scores,
    std::unordered_map<RobotId, uint64_t> time_since_last_loop_per_robot) {
  assert(NULL != vertex_matches);
  vertex_matches->clear();
  if (scores) scores->clear();
  // Detect loop with every robot in the database
  for (const auto& db : db_) {
    std::vector<RobotPoseId> vertex_matches_with_robot;
    std::vector<double> scores_with_robot;
    if (detectLoopWithRobot(db.first,
                            vertex_query,
                            bow_vector_query,
                            &vertex_matches_with_robot,
                            &scores_with_robot,
                            time_since_last_loop_per_robot[db.first])) {
      vertex_matches->insert(vertex_matches->end(),
                             vertex_matches_with_robot.begin(),
                             vertex_matches_with_robot.end());
      if (scores)
        scores->insert(
            scores->end(), scores_with_robot.begin(), scores_with_robot.end());
    }
  }
  if (scores) CHECK_EQ(vertex_matches->size(), scores->size());
  if (!vertex_matches->empty()) return true;
  return false;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
void LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::
    computeMatchedIndices(const RobotPoseId& vertex_query,
                          const RobotPoseId& vertex_match,
                          std::vector<unsigned int>* i_query,
                          std::vector<unsigned int>* i_match) const {
  VLOG(1) << "Computing matched indices between " << vertex_query.first << ":"
          << vertex_query.second << " and " << vertex_match.first << ":"
          << vertex_match.second << ".";
  CHECK_NOTNULL(i_match);
  CHECK_NOTNULL(i_query);
  i_query->clear();
  i_match->clear();

  // Get two best matches between frame descriptors.
  std::vector<DMatchVec> matches;

  CHECK(vlc_frames_.find(vertex_query) != vlc_frames_.end())
      << "VLCFrame for query " << vertex_query.first << ":" << vertex_query.second
      << " does not exist.";
  CHECK(vlc_frames_.find(vertex_match) != vlc_frames_.end())
      << "VLCFrame for match " << vertex_match.first << ":" << vertex_match.second
      << " does not exist.";

  VLCFrame frame_query = vlc_frames_.find(vertex_query)->second;
  VLCFrame frame_match = vlc_frames_.find(vertex_match)->second;

  // check if frames have keypoints and descriptors
  CHECK(!frame_query.keypoints_.empty())
      << "VLCFrame for query " << vertex_query.first << ":" << vertex_query.second
      << " has no keypoints.";
  CHECK(!frame_query.descriptors_mat_.empty())
      << "VLCFrame for query " << vertex_query.first << ":" << vertex_query.second
      << " has no descriptors.";
  CHECK(!frame_match.keypoints_.empty())
      << "VLCFrame for match " << vertex_match.first << ":" << vertex_match.second
      << " has no keypoints.";
  CHECK(!frame_match.descriptors_mat_.empty())
      << "VLCFrame for match " << vertex_match.first << ":" << vertex_match.second
      << " has no descriptors.";

  // check size consistency
  CHECK_EQ(frame_query.keypoints_.size(), frame_query.descriptors_mat_.rows)
      << "VLCFrame for query " << vertex_query.first << ":" << vertex_query.second
      << " has inconsistent keypoints and descriptors size.";
  CHECK_EQ(frame_match.keypoints_.size(), frame_match.descriptors_mat_.rows)
      << "VLCFrame for match " << vertex_match.first << ":" << vertex_match.second
      << " has inconsistent keypoints and descriptors size.";

  matchFeatures(frame_query.keypoints_,
                frame_query.descriptors_mat_,
                frame_match.keypoints_,
                frame_match.descriptors_mat_,
                matches);

  // remove empty matches
  matches.erase(
      std::remove_if(
          matches.begin(), matches.end(), [](const DMatchVec& m) { return m.empty(); }),
      matches.end());

  VLOG(1) << "Found " << matches.size() << " matches.";

  const size_t& n_matches = matches.size();
  for (size_t i = 0; i < n_matches; i++) {
    const DMatchVec& match = matches[i];
    i_query->push_back(match[0].queryIdx);
    i_match->push_back(match[0].trainIdx);
  }

  auto robot_label = fmt::format("{}-{}", vertex_query.first, vertex_match.first);

  // visualizer_->visualizeMatchesKeypoints(
  // robot_label + "-glue", &frame_query, &frame_match, *i_query, *i_match);
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
bool LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::
    geometricVerificationNister(const RobotPoseId& vertex_query,
                                const RobotPoseId& vertex_match,
                                std::vector<unsigned int>* inlier_query,
                                std::vector<unsigned int>* inlier_match,
                                gtsam::Rot3* R_query_match) {
  assert(NULL != inlier_query);
  assert(NULL != inlier_match);

  total_geom_verifications_mono_++;
  last_ransac_stats_ = RansacStats();
  last_ransac_stats_.mono_input = static_cast<int>(inlier_query->size());

  std::vector<unsigned int> i_query = *inlier_query;
  std::vector<unsigned int> i_match = *inlier_match;

  BearingVectors query_versors, match_versors;

  query_versors.resize(i_query.size());
  match_versors.resize(i_match.size());
  for (size_t i = 0; i < i_match.size(); i++) {
    query_versors[i] = vlc_frames_[vertex_query].versors_.at(i_query[i]);
    match_versors[i] = vlc_frames_[vertex_match].versors_.at(i_match[i]);
  }

  auto robot_label = fmt::format("{}-{}", vertex_query.first, vertex_match.first);

  VLOG(1) << "Preparing RANSAC with " << query_versors.size() << " correspondences";

  // Check for valid versors
  size_t valid_versors = 0;
  for (size_t i = 0; i < query_versors.size(); i++) {
    if (query_versors[i].norm() > 1e-6 && match_versors[i].norm() > 1e-6) {
      valid_versors++;
    } else {
      LOG(WARNING) << "Invalid versor at index " << i
                   << " query norm: " << query_versors[i].norm()
                   << " match norm: " << match_versors[i].norm();
    }
  }
  VLOG(1) << "Valid versors: " << valid_versors << " / " << query_versors.size();

  if (query_versors.size() < 5) {
    LOG(WARNING) << "Too few correspondences (" << query_versors.size()
                 << ") for RANSAC, need at least 5";
    return false;
  }

  Adapter adapter(query_versors, match_versors);
  if (std::ofstream* dump = ransac_dump::stream()) {
    ransac_dump::put<int32_t>(dump, 1);
    ransac_dump::put<int32_t>(dump, static_cast<int32_t>(query_versors.size()));
    ransac_dump::put<double>(dump, params_.ransac_threshold_mono_);
    ransac_dump::put<int32_t>(dump, params_.max_ransac_iterations_mono_);
    for (size_t i = 0; i < query_versors.size(); ++i) {
      ransac_dump::putVec3(dump, query_versors[i]);
      ransac_dump::putVec3(dump, match_versors[i]);
    }
    dump->flush();
  }

  // Use RANSAC to solve the central-relative-pose problem.
  opengv::sac::Ransac<RansacProblem> ransac;

  ransac.sac_model_ =
      std::make_shared<RansacProblem>(adapter, RansacProblem::Algorithm::NISTER, true);
  ransac.max_iterations_ = params_.max_ransac_iterations_mono_;
  ransac.threshold_ = params_.ransac_threshold_mono_;

  // Compute transformation via RANSAC.
  VLOG(1) << "Starting Monocular RANSAC for geometric verification.";
  VLOG(1) << "RANSAC params - max_iterations: " << params_.max_ransac_iterations_mono_
          << " threshold: " << params_.ransac_threshold_mono_;
  auto time_ransac_start = std::chrono::high_resolution_clock::now();
  bool ransac_success = ransac.computeModel();
  auto time_ransac_end = std::chrono::high_resolution_clock::now();
  last_ransac_stats_.mono_iterations = ransac.iterations_;
  std::chrono::duration<double> elapsed_ransac = time_ransac_end - time_ransac_start;
  VLOG(1) << "Monocular RANSAC took " << elapsed_ransac.count() * 1000 << " ms.";
  VLOG(1) << "RANSAC result - success: " << ransac_success
          << " iterations performed: " << ransac.iterations_
          << " inliers found: " << ransac.inliers_.size();
  inlier_query->clear();
  inlier_match->clear();
  if (ransac_success) {
    double inlier_percentage =
        static_cast<double>(ransac.inliers_.size()) / query_versors.size();

    VLOG(1) << "Monocular RANSAC found " << ransac.inliers_.size()
            << " inliers, with inlier percentage " << inlier_percentage << ".";

    if (inlier_percentage >= params_.ransac_inlier_percentage_mono_) {
      if (R_query_match) {
        opengv::transformation_t monoT_query_match = ransac.model_coefficients_;
        *R_query_match = gtsam::Rot3(monoT_query_match.block<3, 3>(0, 0));
      }

      for (auto idx : ransac.inliers_) {
        inlier_query->push_back(i_query[idx]);
        inlier_match->push_back(i_match[idx]);
      }
      return true;
    }
  }
  // visualizer_->visualizeMatchesKeypoints(robot_label + "-mono",
  //                                        &vlc_frames_[vertex_query],
  //                                        &vlc_frames_[vertex_match],
  //                                        *inlier_query,
  //                                        *inlier_match);
  return false;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
bool LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::recoverPose(
    const RobotPoseId& vertex_query,
    const RobotPoseId& vertex_match,
    std::vector<unsigned int>* inlier_query,
    std::vector<unsigned int>* inlier_match,
    gtsam::Pose3* T_query_match,
    const gtsam::Rot3* R_query_match_prior) {
  CHECK_NOTNULL(inlier_query);
  CHECK_NOTNULL(inlier_match);
  total_geometric_verifications_++;
  last_ransac_stats_.pnp_forward_iterations = -1;
  last_ransac_stats_.pnp_backward_iterations = -1;
  std::vector<unsigned int> i_query;  // input indices to stereo ransac
  std::vector<unsigned int> i_match;
  std::vector<std::pair<unsigned int, unsigned int>> forward_pairs;
  std::vector<std::pair<unsigned int, unsigned int>> backward_pairs;

  std::vector<gtsam::Vector3, Eigen::aligned_allocator<gtsam::Vector3>>
      bearing_vectors_query, bearing_vectors_match;
  std::vector<gtsam::Point3, Eigen::aligned_allocator<gtsam::Point3>> points_query,
      points_match;

  for (size_t i = 0; i < inlier_match->size(); i++) {
    gtsam::Vector3 point_query =
        vlc_frames_[vertex_query].landmarks_.at(inlier_query->at(i));
    gtsam::Vector3 point_match =
        vlc_frames_[vertex_match].landmarks_.at(inlier_match->at(i));
    auto bearing_vector_query =
        vlc_frames_[vertex_query].versors_.at(inlier_query->at(i));
    auto bearing_vector_match =
        vlc_frames_[vertex_match].versors_.at(inlier_match->at(i));
    if (point_query.norm() > 1e-3) {
      points_query.push_back(point_query);
      bearing_vectors_match.push_back(bearing_vector_match);
      backward_pairs.emplace_back(inlier_query->at(i), inlier_match->at(i));
    }
    if (point_match.norm() > 1e-3) {
      points_match.push_back(point_match);
      bearing_vectors_query.push_back(bearing_vector_query);
      forward_pairs.emplace_back(inlier_query->at(i), inlier_match->at(i));
    }
  }

  // if (f_query.size() < 3) {
  //   LOG(WARNING) << "Too few 3D-3D correspondences (" << f_query.size()
  //                << ") for RANSAC, need at least 3.";
  //   return false;
  // }

  AdapterPnp adapter(bearing_vectors_query, points_match);
  if (R_query_match_prior) {
    // Use input rotation estimate as prior
    adapter.setR(R_query_match_prior->inverse().matrix());
  }

  // Should be similar to current klt_eps, but keep it separate.
  const double reprojection_error = params_.ransac_threshold_;
  const double avg_focal_length = params_.avg_focal_length_;
  const double threshold =
      1.0 - std::cos(std::atan(std::sqrt(2.0) * reprojection_error / avg_focal_length));

  if (std::ofstream* dump = ransac_dump::stream()) {
    ransac_dump::put<int32_t>(dump, 2);
    ransac_dump::put<int32_t>(dump, static_cast<int32_t>(points_match.size()));
    ransac_dump::put<int32_t>(dump, static_cast<int32_t>(points_query.size()));
    ransac_dump::put<double>(dump, threshold);
    ransac_dump::put<int32_t>(dump, params_.max_ransac_iterations_);
    ransac_dump::put<int32_t>(dump, R_query_match_prior ? 1 : 0);
    gtsam::Matrix3 R_prior = gtsam::Matrix3::Identity();
    if (R_query_match_prior) {
      R_prior = R_query_match_prior->matrix();
    }
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) ransac_dump::put<double>(dump, R_prior(r, c));
    for (size_t i = 0; i < points_match.size(); ++i) {
      ransac_dump::putVec3(dump, bearing_vectors_query[i]);
      ransac_dump::putVec3(dump, points_match[i]);
    }
    for (size_t i = 0; i < points_query.size(); ++i) {
      ransac_dump::putVec3(dump, bearing_vectors_match[i]);
      ransac_dump::putVec3(dump, points_query[i]);
    }
    dump->flush();
  }

  // Compute transform using RANSAC 3-point method (Arun).
  // Forward direction: query <- match
  std::shared_ptr<ProblemPnP> ptcloudproblem_ptr(
      new ProblemPnP(adapter, ProblemPnP::EPNP, true));
  opengv::sac::Ransac<ProblemPnP> ransac_forward;
  ransac_forward.sac_model_ = ptcloudproblem_ptr;
  ransac_forward.max_iterations_ = params_.max_ransac_iterations_;
  ransac_forward.threshold_ = threshold;
  ransac_forward.probability_ = 0.99;

  // log input sizes of RANSAC
  VLOG(1) << "RANSAC input - total correspondences: " << bearing_vectors_match.size()
          << " x " << bearing_vectors_query.size();

  // log details and timing of ransac
  VLOG(1) << "Starting Stereo RANSAC (forward) for geometric verification.";
  VLOG(1) << "RANSAC params - max_iterations: " << params_.max_ransac_iterations_
          << " threshold: " << params_.ransac_threshold_;
  auto time_ransac_start = std::chrono::high_resolution_clock::now();

  // Compute transformation via RANSAC (forward).
  bool ransac_forward_success = ransac_forward.computeModel();
  auto time_ransac_end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_ransac = time_ransac_end - time_ransac_start;
  last_ransac_stats_.pnp_forward_input = static_cast<int>(points_match.size());
  last_ransac_stats_.pnp_forward_iterations = ransac_forward.iterations_;
  last_ransac_stats_.pnp_forward_ms = elapsed_ransac.count() * 1000.0;
  VLOG(1) << "Stereo RANSAC (forward) took " << elapsed_ransac.count() * 1000 << " ms.";
  VLOG(1) << "RANSAC result (forward) - success: " << ransac_forward_success
          << " iterations performed: " << ransac_forward.iterations_
          << " inliers found: " << ransac_forward.inliers_.size();

  gtsam::Pose3 T_mcam_qcam;
  std::vector<std::pair<unsigned int, unsigned int>> verified_pairs;

  if (ransac_forward_success) {
    if (ransac_forward.inliers_.size() <
        params_.geometric_verification_min_inlier_count_) {
      VLOG(1) << "Number of inlier correspondences after RANSAC (forward) "
              << ransac_forward.inliers_.size() << " is too low.";
      return false;
    }

    double inlier_percentage_forward =
        static_cast<double>(ransac_forward.inliers_.size()) /
        bearing_vectors_match.size();
    if (inlier_percentage_forward <
        params_.geometric_verification_min_inlier_percentage_) {
      VLOG(1) << "Percentage of inlier correspondences after RANSAC (forward) "
              << inlier_percentage_forward << " is too low.";
      return false;
    }

    opengv::transformation_t T_forward;
    ptcloudproblem_ptr->optimizeModelCoefficients(
        ransac_forward.inliers_, ransac_forward.model_coefficients_, T_forward);
    gtsam::Matrix T_mat = gtsam::Matrix::Identity(4, 4);
    T_mat.block<3, 4>(0, 0) = T_forward;
    T_mcam_qcam = gtsam::Pose3(T_mat);
    verified_pairs.reserve(ransac_forward.inliers_.size());
    for (const auto index : ransac_forward.inliers_) {
      const size_t pair_index = static_cast<size_t>(index);
      CHECK_LT(pair_index, forward_pairs.size());
      verified_pairs.push_back(forward_pairs[pair_index]);
    }
  } else {
    // run backward RANSAC if forward fails
    VLOG(1) << "Starting Stereo RANSAC (backward)";
    AdapterPnp adapter_backward(bearing_vectors_match, points_query);
    if (R_query_match_prior) {
      // Use input rotation estimate as prior
      adapter_backward.setR(R_query_match_prior->matrix());
    }
    auto pnp_backward_problem_ptr =
        std::make_shared<ProblemPnP>(adapter_backward, ProblemPnP::EPNP, true);
    opengv::sac::Ransac<ProblemPnP> ransac_backward;
    ransac_backward.sac_model_ = pnp_backward_problem_ptr;
    ransac_backward.max_iterations_ = params_.max_ransac_iterations_;
    ransac_backward.threshold_ = threshold;
    ransac_backward.probability_ = 0.99;
    const auto time_backward_start = std::chrono::high_resolution_clock::now();
    bool ransac_backward_success = ransac_backward.computeModel();
    last_ransac_stats_.pnp_backward_input = static_cast<int>(points_query.size());
    last_ransac_stats_.pnp_backward_iterations = ransac_backward.iterations_;
    last_ransac_stats_.pnp_backward_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - time_backward_start)
            .count();
    VLOG(1) << "RANSAC result (backward) - success: " << ransac_backward_success
            << " iterations performed: " << ransac_backward.iterations_
            << " inliers found: " << ransac_backward.inliers_.size();
    if (not ransac_backward_success) {
      return false;
    }
    if (ransac_backward.inliers_.size() <
        params_.geometric_verification_min_inlier_count_) {
      VLOG(1) << "Number of inlier correspondences after RANSAC (backward) "
              << ransac_backward.inliers_.size() << " is too low.";
      return false;
    }
    if (static_cast<double>(ransac_backward.inliers_.size()) /
            bearing_vectors_query.size() <
        params_.geometric_verification_min_inlier_percentage_) {
      VLOG(1) << "Percentage of inlier correspondences after RANSAC (backward) "
              << static_cast<double>(ransac_backward.inliers_.size()) /
                     bearing_vectors_query.size()
              << " is too low.";
      return false;
    }

    opengv::transformation_t T_backward;
    pnp_backward_problem_ptr->optimizeModelCoefficients(
        ransac_backward.inliers_, ransac_backward.model_coefficients_, T_backward);
    gtsam::Matrix T_mat = gtsam::Matrix::Identity(4, 4);
    T_mat.block<3, 4>(0, 0) = T_backward;
    gtsam::Pose3 T_qcam_mcam = gtsam::Pose3(T_mat);
    T_mcam_qcam = T_qcam_mcam.inverse();
    verified_pairs.reserve(ransac_backward.inliers_.size());
    for (const auto index : ransac_backward.inliers_) {
      const size_t pair_index = static_cast<size_t>(index);
      CHECK_LT(pair_index, backward_pairs.size());
      verified_pairs.push_back(backward_pairs[pair_index]);
    }
  }

  gtsam::Pose3 T_qbody_qcam = vlc_frames_[vertex_query].T_base_cam_;
  gtsam::Pose3 T_mbody_mcam = vlc_frames_[vertex_match].T_base_cam_;

  // check if T_base_cam_ is identity
  if (T_qbody_qcam.equals(gtsam::Pose3(), 1e-6)) {
    LOG(FATAL) << "T_base_cam_ for query frame " << vertex_query.first << ":"
               << vertex_query.second << " is identity.";
  }
  if (T_mbody_mcam.equals(gtsam::Pose3(), 1e-6)) {
    LOG(FATAL) << "T_base_cam_ for match frame " << vertex_match.first << ":"
               << vertex_match.second << " is identity.";
  }

  gtsam::Pose3 T_qbody_mbody =
      T_qbody_qcam * T_mcam_qcam.inverse() * T_mbody_mcam.inverse();

  // Output is the averaged 3D transformation from the match frame to the query frame
  *T_query_match = T_qbody_mbody;

  // Return the actual descriptor indices retained by stereo RANSAC so
  // downstream consumers can preserve landmark correspondences.
  inlier_query->clear();
  inlier_match->clear();
  inlier_query->reserve(verified_pairs.size());
  inlier_match->reserve(verified_pairs.size());
  for (const auto & [query_index, match_index] : verified_pairs) {
    inlier_query->push_back(query_index);
    inlier_match->push_back(match_index);
  }

  return true;
}

template <typename Database, typename FeatureDetector, typename FeatureMatcher>
bool LoopClosureDetector<Database, FeatureDetector, FeatureMatcher>::
    recoverPoseSim3(const RobotPoseId& vertex_query,
                    const RobotPoseId& vertex_match,
                    std::vector<unsigned int>* inlier_query,
                    std::vector<unsigned int>* inlier_match,
                    gtsam::Similarity3* T_query_match,
                    size_t* valid_pair_count,
                    const gtsam::Rot3* R_query_match_prior) {
  CHECK_NOTNULL(inlier_query);
  CHECK_NOTNULL(inlier_match);
  CHECK_NOTNULL(T_query_match);
  if (valid_pair_count) {
    *valid_pair_count = 0;
  }

  if (params_.stereo_verification_method_ == "opengv_pnp") {
    gtsam::Pose3 pose;
    const bool success = recoverPose(vertex_query,
                                     vertex_match,
                                     inlier_query,
                                     inlier_match,
                                     &pose,
                                     R_query_match_prior);
    if (success) {
      *T_query_match = similarityFromPose(pose);
    }
    return success;
  }
  const bool use_teaser =
      params_.stereo_verification_method_ == "teaser_sim3";
  const bool use_orbslam3 =
      params_.stereo_verification_method_ == "orbslam3_sim3";
  if (!use_teaser && !use_orbslam3) {
    throw std::invalid_argument("Unsupported stereo_verification_method: " +
                                params_.stereo_verification_method_);
  }
  if (inlier_query->size() != inlier_match->size()) {
    return false;
  }

  total_geometric_verifications_++;
  using PointVector =
      std::vector<gtsam::Point3, Eigen::aligned_allocator<gtsam::Point3>>;
  PointVector source_points;
  PointVector destination_points;
  std::vector<std::pair<unsigned int, unsigned int>> descriptor_pairs;
  source_points.reserve(inlier_query->size());
  destination_points.reserve(inlier_query->size());
  descriptor_pairs.reserve(inlier_query->size());
  for (size_t index = 0; index < inlier_query->size(); ++index) {
    const unsigned int query_index = inlier_query->at(index);
    const unsigned int match_index = inlier_match->at(index);
    source_points.push_back(vlc_frames_[vertex_match].landmarks_.at(match_index));
    destination_points.push_back(
        vlc_frames_[vertex_query].landmarks_.at(query_index));
    descriptor_pairs.emplace_back(query_index, match_index);
  }

  const size_t min_inlier_count = static_cast<size_t>(
      std::max(0.0, params_.geometric_verification_min_inlier_count_));
  gtsam::Similarity3 qcam_T_mcam;
  std::vector<std::pair<unsigned int, unsigned int>> verified_pairs;
  size_t method_valid_pair_count = 0;
  if (use_teaser) {
    TeaserSim3Params teaser_params;
    teaser_params.noise_bound_m = params_.teaser_noise_bound_m_;
    teaser_params.min_scale = params_.teaser_min_scale_;
    teaser_params.max_scale = params_.teaser_max_scale_;
    teaser_params.min_inlier_count = min_inlier_count;
    teaser_params.min_inlier_percentage =
        params_.geometric_verification_min_inlier_percentage_;
    const TeaserSim3Estimate estimate = estimateTeaserSim3(
        source_points, destination_points, descriptor_pairs, teaser_params);
    method_valid_pair_count = estimate.valid_pair_count;
    if (!estimate.success) {
      if (valid_pair_count) {
        *valid_pair_count = method_valid_pair_count;
      }
      return false;
    }
    qcam_T_mcam = estimate.destination_T_source;
    verified_pairs = estimate.descriptor_inlier_pairs;
  } else {
    Orbslam3Sim3Params orbslam3_params;
    orbslam3_params.reprojection_threshold_px =
        params_.orbslam3_reprojection_threshold_px_;
    orbslam3_params.average_focal_length_px = params_.avg_focal_length_;
    orbslam3_params.min_scale = params_.orbslam3_min_scale_;
    orbslam3_params.max_scale = params_.orbslam3_max_scale_;
    orbslam3_params.min_inlier_count = min_inlier_count;
    orbslam3_params.min_inlier_percentage =
        params_.geometric_verification_min_inlier_percentage_;
    orbslam3_params.max_ransac_iterations = params_.max_ransac_iterations_;
    const Orbslam3Sim3Estimate estimate = estimateOrbslam3Sim3(
        source_points, destination_points, descriptor_pairs, orbslam3_params);
    method_valid_pair_count = estimate.valid_pair_count;
    if (!estimate.success) {
      if (valid_pair_count) {
        *valid_pair_count = method_valid_pair_count;
      }
      return false;
    }
    qcam_T_mcam = estimate.destination_T_source;
    verified_pairs = estimate.descriptor_inlier_pairs;
  }
  if (valid_pair_count) {
    *valid_pair_count = method_valid_pair_count;
  }

  const gtsam::Similarity3 qbody_T_qcam =
      similarityFromPose(vlc_frames_[vertex_query].T_base_cam_);
  const gtsam::Similarity3 mbody_T_mcam =
      similarityFromPose(vlc_frames_[vertex_match].T_base_cam_);
  *T_query_match =
      qbody_T_qcam * qcam_T_mcam * mbody_T_mcam.inverse();

  inlier_query->clear();
  inlier_match->clear();
  inlier_query->reserve(verified_pairs.size());
  inlier_match->reserve(verified_pairs.size());
  for (const auto& [query_index, match_index] : verified_pairs) {
    inlier_query->push_back(query_index);
    inlier_match->push_back(match_index);
  }
  return true;
}

}  // namespace kimera_multi_lcd
