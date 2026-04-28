#include "stereo_depth_webcam/CameraDevice.h"

namespace DepthVision {
    CameraDevice::CameraDevice(const ApplicationConfig& config) : config_(config) {
        // First, load calibration
        if (!config_.loadCalibration()) {
            Logger::log(Logger::Level::WARNING, 
                "Using uncalibrated camera settings");
            return;
        }

        // Open camera (let OpenCV auto-detect best backend)
        camera_.open(config.camera_index, cv::CAP_V4L2);

        if (!isOpen()) {
            Logger::log(Logger::Level::ERROR, 
                "Failed to open camera with index " + std::to_string(config.camera_index));
            throw std::runtime_error("Camera initialization failed");
        }
        
        // Set camera properties
        camera_.set(cv::CAP_PROP_FRAME_WIDTH, config.combined_size.width);
        camera_.set(cv::CAP_PROP_FRAME_HEIGHT, config.combined_size.height);
        camera_.set(cv::CAP_PROP_FPS, config.frame_rate);
        
        // Convert JSON matrices to OpenCV matrices
        auto& calib_data = config_.calibration_data;

        // Left camera matrices
        camera_matrix_left_ = jsonToMat(calib_data["left_camera"]["camera_matrix"]);
        dist_coeffs_left_ = jsonToMat(calib_data["left_camera"]["dist_coeffs"]);

        // Right camera matrices
        camera_matrix_right_ = jsonToMat(calib_data["right_camera"]["camera_matrix"]);
        dist_coeffs_right_ = jsonToMat(calib_data["right_camera"]["dist_coeffs"]);

        // Q matrix for depth computation
        Q_matrix_ = jsonToMat(calib_data["stereo"]["Q"]);
        
        // Store additional matrices for ROS camera info
        R_matrix_ = jsonToMat(calib_data["stereo"]["R"]);
        T_matrix_ = jsonToMat(calib_data["stereo"]["T"]);
        
        if (calib_data["stereo"]["rectification"].contains("P1")) {
            P_left_ = jsonToMat(calib_data["stereo"]["rectification"]["P1"]);
        }
        
        if (calib_data["stereo"]["rectification"].contains("P2")) {
            P_right_ = jsonToMat(calib_data["stereo"]["rectification"]["P2"]);
        }

        // Load rectification transforms
        if (calib_data["stereo"]["rectification"].contains("R1")) {
            R1_ = jsonToMat(calib_data["stereo"]["rectification"]["R1"]);
            Logger::log(Logger::Level::INFO, "Loaded R1 rectification matrix");
        } else {
            Logger::log(Logger::Level::ERROR, "R1 matrix not found in calibration data");
        }

        if (calib_data["stereo"]["rectification"].contains("R2")) {
            R2_ = jsonToMat(calib_data["stereo"]["rectification"]["R2"]);
            Logger::log(Logger::Level::INFO, "Loaded R2 rectification matrix");
        } else {
            Logger::log(Logger::Level::ERROR, "R2 matrix not found in calibration data");
        }

        // Initialize stereo rectification maps (computed once for efficiency)
        if (!R1_.empty() && !R2_.empty()) {
            Logger::log(Logger::Level::INFO,
                "Initializing rectification maps for " +
                std::to_string(config.single_size.width) + "x" +
                std::to_string(config.single_size.height) + " images");

            // Compute proper projection matrices for rectified images
            // alpha=0 crops to valid pixels only, alpha=1 keeps all source pixels
            cv::Mat P_new_left = cv::getOptimalNewCameraMatrix(
                camera_matrix_left_, dist_coeffs_left_, config.single_size, 0);

            cv::Mat P_new_right = cv::getOptimalNewCameraMatrix(
                camera_matrix_right_, dist_coeffs_right_, config.single_size, 0);

            Logger::log(Logger::Level::INFO,
                "Computed new projection matrices (replacing bad P matrices from calibration)");

            cv::initUndistortRectifyMap(
                camera_matrix_left_, dist_coeffs_left_, R1_, P_new_left,
                config.single_size, CV_16SC2,
                map1_left_, map2_left_
            );

            cv::initUndistortRectifyMap(
                camera_matrix_right_, dist_coeffs_right_, R2_, P_new_right,
                config.single_size, CV_16SC2,
                map1_right_, map2_right_
            );

            // Compute valid ROI after rectification
            valid_roi_left_ = cv::getValidDisparityROI(
                cv::Rect(0, 0, config.single_size.width, config.single_size.height),
                cv::Rect(0, 0, config.single_size.width, config.single_size.height),
                0, config.sgbm_num_disparities, config.sgbm_block_size
            );
            valid_roi_right_ = valid_roi_left_;  // Same for stereo pair

            Logger::log(Logger::Level::INFO, "Stereo rectification maps initialized");
        }

        // Log calibration details
        Logger::log(Logger::Level::INFO, "Camera calibration loaded successfully");
    }
    
    cv::Mat CameraDevice::jsonToMat(const nlohmann::json& json_matrix) {
        // Convert JSON array to OpenCV matrix
        cv::Mat matrix(json_matrix.size(), json_matrix[0].size(), CV_64F);
        
        for (size_t i = 0; i < json_matrix.size(); ++i) {
            for (size_t j = 0; j < json_matrix[i].size(); ++j) {
                matrix.at<double>(i, j) = json_matrix[i][j].get<double>();
            }
        }
        
        return matrix;
    }
    
    std::pair<cv::Mat, cv::Mat> CameraDevice::captureFrames() {
        cv::Mat full_frame;
        if (!camera_.read(full_frame)) {
            Logger::log(Logger::Level::ERROR, "Failed to capture frame");
            return {cv::Mat(), cv::Mat()};
        }
        
        // Split frame into left and right
        int mid = full_frame.cols / 2;
        cv::Mat left_frame = full_frame(cv::Rect(0, 0, mid, full_frame.rows));
        cv::Mat right_frame = full_frame(cv::Rect(mid, 0, mid, full_frame.rows));
        
        return {left_frame, right_frame};
    }
    
    std::pair<cv::Mat, cv::Mat> CameraDevice::undistortFrames(
        const cv::Mat& left_frame,
        const cv::Mat& right_frame
    ) {
        // If no calibration data, return original frames
        if (camera_matrix_left_.empty() || camera_matrix_right_.empty()) {
            return {left_frame, right_frame};
        }

        cv::Mat left_undistorted, right_undistorted;
        cv::undistort(left_frame, left_undistorted,
            camera_matrix_left_, dist_coeffs_left_);
        cv::undistort(right_frame, right_undistorted,
            camera_matrix_right_, dist_coeffs_right_);

        return {left_undistorted, right_undistorted};
    }

    std::pair<cv::Mat, cv::Mat> CameraDevice::rectifyFrames(
        const cv::Mat& left_frame,
        const cv::Mat& right_frame
    ) {
        // Validate input frames
        if (left_frame.empty() || right_frame.empty()) {
            Logger::log(Logger::Level::ERROR,
                "Empty input frames to rectifyFrames()");
            return {left_frame, right_frame};
        }

        // If no rectification maps, return original frames
        if (map1_left_.empty() || map1_right_.empty()) {
            static bool logged_no_maps = false;
            if (!logged_no_maps) {
                Logger::log(Logger::Level::WARNING,
                    "Rectification maps not available, returning unrectified frames");
                logged_no_maps = true;
            }
            return {left_frame, right_frame};
        }

        // Log dimensions on first call
        static bool logged_dims = false;
        if (!logged_dims) {
            Logger::log(Logger::Level::INFO,
                "Rectifying frames: input=" + std::to_string(left_frame.cols) + "x" + std::to_string(left_frame.rows) +
                " type=" + std::to_string(left_frame.type()) +
                ", map1=" + std::to_string(map1_left_.cols) + "x" + std::to_string(map1_left_.rows) +
                " type=" + std::to_string(map1_left_.type()));
            logged_dims = true;
        }

        cv::Mat left_rectified, right_rectified;

        // Apply rectification using precomputed maps (fast)
        try {
            cv::remap(left_frame, left_rectified, map1_left_, map2_left_, cv::INTER_LINEAR);
            cv::remap(right_frame, right_rectified, map1_right_, map2_right_, cv::INTER_LINEAR);

            // Validate output
            if (left_rectified.empty() || right_rectified.empty()) {
                Logger::log(Logger::Level::ERROR, "Rectification produced empty images");
                return {left_frame, right_frame};
            }

            // Check if images are all black (debug)
            static bool logged_content = false;
            if (!logged_content) {
                cv::Mat gray;
                cv::cvtColor(left_rectified, gray, cv::COLOR_BGR2GRAY);
                double min_val, max_val;
                cv::minMaxLoc(gray, &min_val, &max_val);
                Logger::log(Logger::Level::INFO,
                    "Rectified image pixel range: min=" + std::to_string(min_val) +
                    ", max=" + std::to_string(max_val) +
                    ", size=" + std::to_string(left_rectified.cols) + "x" + std::to_string(left_rectified.rows));
                logged_content = true;
            }
        } catch (const cv::Exception& e) {
            Logger::log(Logger::Level::ERROR,
                "Rectification failed: " + std::string(e.what()));
            return {left_frame, right_frame};
        }

        return {left_rectified, right_rectified};
    }

    bool CameraDevice::isOpen() const {
        return camera_.isOpened();
    }
    
    void CameraDevice::release() {
        camera_.release();
    }
    
    void CameraDevice::matToRosMatrix(const cv::Mat& mat, 
                                     double* ros_matrix, 
                                     const int rows, 
                                     const int cols) const {
        // Convert OpenCV matrix to ROS matrix
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                ros_matrix[i * cols + j] = mat.at<double>(i, j);
            }
        }
    }
    
    sensor_msgs::msg::CameraInfo CameraDevice::getLeftCameraInfo() const {
        sensor_msgs::msg::CameraInfo camera_info;
        
        // Set frame_id and resolution
        camera_info.header.frame_id = config_.rgb_frame_id;
        camera_info.width = config_.single_size.width;
        camera_info.height = config_.single_size.height;
        
        // Set camera matrix (intrinsics)
        if (!camera_matrix_left_.empty()) {
            matToRosMatrix(camera_matrix_left_, camera_info.k.data(), 3, 3);
        }
        
        // Set projection matrix
        if (!P_left_.empty()) {
            matToRosMatrix(P_left_, camera_info.p.data(), 3, 4);
        }
        
        // Set distortion coefficients
        if (!dist_coeffs_left_.empty()) {
            camera_info.distortion_model = "plumb_bob";
            camera_info.d.resize(dist_coeffs_left_.total());
            for (size_t i = 0; i < dist_coeffs_left_.total(); ++i) {
                camera_info.d[i] = dist_coeffs_left_.at<double>(0, i);
            }
        }
        
        return camera_info;
    }
    
    sensor_msgs::msg::CameraInfo CameraDevice::getRightCameraInfo() const {
        sensor_msgs::msg::CameraInfo camera_info;
        
        // Set frame_id and resolution
        camera_info.header.frame_id = config_.rgb_frame_id;
        camera_info.width = config_.single_size.width;
        camera_info.height = config_.single_size.height;
        
        // Set camera matrix (intrinsics)
        if (!camera_matrix_right_.empty()) {
            matToRosMatrix(camera_matrix_right_, camera_info.k.data(), 3, 3);
        }
        
        // Set projection matrix
        if (!P_right_.empty()) {
            matToRosMatrix(P_right_, camera_info.p.data(), 3, 4);
        }
        
        // Set distortion coefficients
        if (!dist_coeffs_right_.empty()) {
            camera_info.distortion_model = "plumb_bob";
            camera_info.d.resize(dist_coeffs_right_.total());
            for (size_t i = 0; i < dist_coeffs_right_.total(); ++i) {
                camera_info.d[i] = dist_coeffs_right_.at<double>(0, i);
            }
        }
        
        return camera_info;
    }
}