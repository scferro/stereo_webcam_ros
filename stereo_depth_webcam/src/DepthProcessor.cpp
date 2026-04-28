#include "stereo_depth_webcam/DepthProcessor.h"

namespace DepthVision {
    DepthProcessor::DepthProcessor(const ApplicationConfig& config) : config_(config) {
        // Calculate P1 and P2 parameters using the proper formula
        // P1 = 8 * channels * blockSize^2
        // P2 = 32 * channels * blockSize^2
        // For grayscale images, channels = 1
        int channels = 1;
        int blockSize = config_.sgbm_block_size;
        int P1 = 8 * channels * blockSize * blockSize;
        int P2 = 32 * channels * blockSize * blockSize;

        // Create stereo matcher with configuration from config file
        stereo_matcher_ = cv::StereoSGBM::create(
            config_.sgbm_min_disparity,        // Minimum disparity
            config_.sgbm_num_disparities,      // Number of disparities (must be divisible by 16)
            config_.sgbm_block_size,           // Block size for matching
            P1,                                 // P1 parameter (controlling smooth regions)
            P2,                                 // P2 parameter (controlling less smooth regions)
            config_.sgbm_disp12_max_diff,      // Maximum allowed difference in disparity
            config_.sgbm_pre_filter_cap,       // Prefilter cap for normalization
            config_.sgbm_uniqueness_ratio,     // Uniqueness ratio for matched pixels
            config_.sgbm_speckle_window_size,  // Speckle window size to filter out noise
            config_.sgbm_speckle_range         // Speckle range for noise filtering
        );

        Logger::log(Logger::Level::INFO,
            "DepthProcessor initialized with SGBM parameters: "
            "numDisparities=" + std::to_string(config_.sgbm_num_disparities) +
            ", blockSize=" + std::to_string(config_.sgbm_block_size) +
            ", P1=" + std::to_string(P1) + ", P2=" + std::to_string(P2));
    }
    
    std::tuple<cv::Mat, cv::Mat, cv::Mat> DepthProcessor::computeDepth(
        const cv::Mat& left_frame, 
        const cv::Mat& right_frame,
        const cv::Mat& Q_matrix
    ) {
        // Compute advanced depth using Q matrix
        cv::Mat depth_map = computeAdvancedDepth(left_frame, right_frame, Q_matrix);
        
        // Apply additional filtering
        depth_map = filterDepthMap(depth_map);
        
        // Create visualizations
        cv::Mat depth_vis = createDepthVisualization(depth_map);
        cv::Mat invalid_mask = createInvalidMask(depth_map);
        
        return {depth_map, depth_vis, invalid_mask};
    }
    
    void DepthProcessor::updateParameters(float min_depth, float max_depth) {
        config_.min_depth = min_depth;
        config_.max_depth = max_depth;
    }

    cv::Mat DepthProcessor::preprocessFrame(const cv::Mat& frame) {
        // Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) if enabled
        if (config_.enable_clahe) {
            cv::Mat clahe_result;
            cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
                config_.clahe_clip_limit,
                cv::Size(config_.clahe_tile_grid_size, config_.clahe_tile_grid_size)
            );
            clahe->apply(frame, clahe_result);
            return clahe_result;
        }
        return frame.clone();
    }

    cv::Mat DepthProcessor::computeAdvancedDepth(
        const cv::Mat& left_frame,
        const cv::Mat& right_frame,
        const cv::Mat& Q_matrix
    ) {
        // Validate input matrices
        if (left_frame.empty() || right_frame.empty() || Q_matrix.empty()) {
            Logger::log(Logger::Level::ERROR, "Invalid input matrices for depth computation");
            return cv::Mat();
        }

        // Convert to grayscale
        cv::Mat left_gray, right_gray;
        cv::cvtColor(left_frame, left_gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(right_frame, right_gray, cv::COLOR_BGR2GRAY);

        // Apply preprocessing (CLAHE) to improve contrast
        left_gray = preprocessFrame(left_gray);
        right_gray = preprocessFrame(right_gray);

        // Compute disparity
        cv::Mat disparity;
        try {
            stereo_matcher_->compute(left_gray, right_gray, disparity);
        } catch (const cv::Exception& e) {
            Logger::log(Logger::Level::ERROR, "Disparity computation failed: " + std::string(e.what()));
            return cv::Mat();
        }

        if (disparity.empty()) {
            Logger::log(Logger::Level::ERROR, "Disparity computation produced empty result");
            return cv::Mat();
        }

        // Convert disparity to float
        cv::Mat float_disparity;
        disparity.convertTo(float_disparity, CV_32F, 1.0 / 16.0);

        // Reproject to 3D
        cv::Mat points4D;
        try {
            cv::reprojectImageTo3D(float_disparity, points4D, Q_matrix);
        } catch (const cv::Exception& e) {
            Logger::log(Logger::Level::ERROR, "3D reprojection failed: " + std::string(e.what()));
            return cv::Mat();
        }

        // Extract depth (Z coordinate)
        cv::Mat depth_channels[3];
        cv::split(points4D, depth_channels);
        cv::Mat depth_map = depth_channels[2];  // Z coordinate

        // Filter out extreme depths
        cv::Mat mask;
        cv::inRange(depth_map, config_.min_depth, config_.max_depth, mask);

        cv::Mat filtered_depth_map;
        depth_map.copyTo(filtered_depth_map, mask);

        return filtered_depth_map;
    }
    
    cv::Mat DepthProcessor::filterDepthMap(const cv::Mat& depth_map) {
        // Just return the depth map as-is
        // (Median blur doesn't work on floating-point depth values)
        return depth_map;
    }
    
    cv::Mat DepthProcessor::createDepthVisualization(const cv::Mat& depth_map) {
        // Normalize depth map to 0-255 range for visualization
        cv::Mat normalized_depth;
        cv::normalize(depth_map, normalized_depth, 0, 255, cv::NORM_MINMAX, CV_8U);
        
        // Apply color map for intuitive depth representation
        cv::Mat depth_color;
        cv::applyColorMap(normalized_depth, depth_color, cv::COLORMAP_HOT);
        
        return depth_color;
    }
    
    cv::Mat DepthProcessor::createInvalidMask(const cv::Mat& depth_map) {
        // Create a mask for depth values outside valid range
        cv::Mat mask;
        cv::inRange(depth_map, 
            config_.min_depth, 
            config_.max_depth, 
            mask
        );
        return mask;
    }
}