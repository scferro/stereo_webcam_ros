#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.hpp>
#include <stereo_depth_webcam/CameraDevice.h>
#include <stereo_depth_webcam/DepthProcessor.h>
#include <stereo_depth_webcam/config.h>
#include <filesystem>

class StereoDepthNode : public rclcpp::Node {
public:
    StereoDepthNode() : Node("stereo_depth_node") {
        // Declare parameters
        this->declare_parameter("config_file", "");
        
        // Get config file path
        std::string config_file = this->get_parameter("config_file").as_string();
        if (config_file.empty()) {
            RCLCPP_ERROR(this->get_logger(), "No configuration file specified. Use --ros-args -p config_file:=path/to/config.yaml");
            throw std::runtime_error("Configuration file required");
        }
        
        // Make sure config file exists and is readable
        if (!std::filesystem::exists(config_file)) {
            RCLCPP_ERROR(this->get_logger(), "Configuration file not found: %s", config_file.c_str());
            throw std::runtime_error("Configuration file not found");
        }
        
        RCLCPP_INFO(this->get_logger(), "Loading configuration from: %s", config_file.c_str());
        
        // Load configuration
        config_ = std::make_shared<DepthVision::ApplicationConfig>();
        if (!config_->loadConfig(config_file)) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load configuration");
            throw std::runtime_error("Configuration loading failed");
        }
        
        // Set up ROS logging for DepthVision logger
        auto logger = this->get_logger();
        auto log_callback = [logger](DepthVision::Logger::Level level, const std::string& message) {
            switch (level) {
                case DepthVision::Logger::Level::INFO:
                    RCLCPP_INFO(logger, "%s", message.c_str());
                    break;
                case DepthVision::Logger::Level::WARNING:
                    RCLCPP_WARN(logger, "%s", message.c_str());
                    break;
                case DepthVision::Logger::Level::ERROR:
                    RCLCPP_ERROR(logger, "%s", message.c_str());
                    break;
            }
        };
        
        // Initialize the camera device
        try {
            camera_ = std::make_unique<DepthVision::CameraDevice>(*config_);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Camera initialization failed: %s", e.what());
            throw;
        }
        
        // Initialize the depth processor
        processor_ = std::make_unique<DepthVision::DepthProcessor>(*config_);
        
        // Create publishers
        rgb_pub_ = image_transport::create_publisher(this, config_->camera_name + "/rgb/image_raw");  // Backward compat
        depth_pub_ = image_transport::create_publisher(this, config_->camera_name + "/depth/image_raw");
        depth_visual_pub_ = image_transport::create_publisher(this, config_->camera_name + "/depth/image_visual");

        // New stereo image publishers
        left_raw_pub_ = image_transport::create_publisher(this, config_->camera_name + "/left/image_raw");
        right_raw_pub_ = image_transport::create_publisher(this, config_->camera_name + "/right/image_raw");
        left_rect_pub_ = image_transport::create_publisher(this, config_->camera_name + "/left/image_rect");
        right_rect_pub_ = image_transport::create_publisher(this, config_->camera_name + "/right/image_rect");

        // Camera info publishers
        left_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            config_->camera_name + "/left/camera_info", 10);
        right_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            config_->camera_name + "/right/camera_info", 10);
        depth_info_pub_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
            config_->camera_name + "/depth/camera_info", 10);

        // Compute depth skip ratio for separate RGB/depth rates
        if (config_->depth_frame_rate > 0) {
            depth_skip_ratio_ = static_cast<size_t>(std::round(config_->rgb_frame_rate / config_->depth_frame_rate));
            if (depth_skip_ratio_ < 1) depth_skip_ratio_ = 1;
        }

        // Create timer for frame capture at RGB rate (faster)
        double frame_period = 1.0 / config_->rgb_frame_rate;
        timer_ = this->create_wall_timer(
            std::chrono::duration<double>(frame_period),
            std::bind(&StereoDepthNode::captureCallback, this));
        
        RCLCPP_INFO(this->get_logger(), "Stereo depth node initialized");
        RCLCPP_INFO(this->get_logger(), "RGB publishing rate: %.1f FPS", config_->rgb_frame_rate);
        RCLCPP_INFO(this->get_logger(), "Depth computation rate: %.1f FPS (every %zu frames)",
                    config_->depth_frame_rate, depth_skip_ratio_);
    }
    
    ~StereoDepthNode() {
        if (camera_) {
            camera_->release();
        }
    }
    
private:
    void captureCallback() {
        // Check if camera is still open
        if (!camera_ || !camera_->isOpen()) {
            RCLCPP_ERROR(this->get_logger(), "Camera not available");
            return;
        }

        // Capture stereo frames (raw from camera)
        auto [left_raw, right_raw] = camera_->captureFrames();

        // Validate frame capture
        if (left_raw.empty() || right_raw.empty()) {
            RCLCPP_ERROR(this->get_logger(), "Failed to capture frames");
            return;
        }

        auto current_time = this->now();

        // Publish unrectified (raw) images
        sensor_msgs::msg::Image::SharedPtr left_raw_msg =
            cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", left_raw).toImageMsg();
        left_raw_msg->header.stamp = current_time;
        left_raw_msg->header.frame_id = config_->rgb_frame_id;
        left_raw_pub_.publish(left_raw_msg);

        sensor_msgs::msg::Image::SharedPtr right_raw_msg =
            cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", right_raw).toImageMsg();
        right_raw_msg->header.stamp = current_time;
        right_raw_msg->header.frame_id = config_->rgb_frame_id;
        right_raw_pub_.publish(right_raw_msg);

        // Apply stereo rectification for proper epipolar alignment
        auto [left_rect, right_rect] = camera_->rectifyFrames(left_raw, right_raw);

        // Publish rectified images
        sensor_msgs::msg::Image::SharedPtr left_rect_msg =
            cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", left_rect).toImageMsg();
        left_rect_msg->header.stamp = current_time;
        left_rect_msg->header.frame_id = config_->rgb_frame_id;
        left_rect_pub_.publish(left_rect_msg);

        sensor_msgs::msg::Image::SharedPtr right_rect_msg =
            cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", right_rect).toImageMsg();
        right_rect_msg->header.stamp = current_time;
        right_rect_msg->header.frame_id = config_->rgb_frame_id;
        right_rect_pub_.publish(right_rect_msg);

        // Publish backward-compatible RGB image (rectified left)
        rgb_pub_.publish(left_rect_msg);

        // Prepare and publish camera info messages
        auto left_info = camera_->getLeftCameraInfo();
        auto right_info = camera_->getRightCameraInfo();
        left_info.header.stamp = current_time;
        right_info.header.stamp = current_time;
        left_info_pub_->publish(left_info);
        right_info_pub_->publish(right_info);

        // Depth computation (only every Nth frame based on skip ratio)
        frame_counter_++;
        if (frame_counter_ % depth_skip_ratio_ == 0) {
            // Compute depth using rectified frames and Q matrix
            auto [depth_map, depth_vis, invalid_mask] =
                processor_->computeDepth(left_rect, right_rect, camera_->getQMatrix());

            // Publish depth image if valid
            if (!depth_map.empty()) {
                // Convert to ROS format (meters, 32FC1)
                sensor_msgs::msg::Image::SharedPtr depth_msg =
                    cv_bridge::CvImage(std_msgs::msg::Header(), "32FC1", depth_map).toImageMsg();
                depth_msg->header.stamp = current_time;
                depth_msg->header.frame_id = config_->depth_frame_id;
                depth_pub_.publish(depth_msg);

                // Publish depth camera info
                right_info.header.frame_id = config_->depth_frame_id;
                depth_info_pub_->publish(right_info);

                // Publish visualization
                if (!depth_vis.empty()) {
                    sensor_msgs::msg::Image::SharedPtr depth_vis_msg =
                        cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", depth_vis).toImageMsg();
                    depth_vis_msg->header.stamp = current_time;
                    depth_vis_msg->header.frame_id = config_->depth_frame_id;
                    depth_visual_pub_.publish(depth_vis_msg);
                }
            }
        }
    }
    
    // ROS publishers
    image_transport::Publisher rgb_pub_;  // Keep for backward compatibility
    image_transport::Publisher depth_pub_;
    image_transport::Publisher depth_visual_pub_;

    // New stereo image publishers
    image_transport::Publisher left_raw_pub_;
    image_transport::Publisher right_raw_pub_;
    image_transport::Publisher left_rect_pub_;
    image_transport::Publisher right_rect_pub_;

    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr left_info_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr right_info_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr depth_info_pub_;

    // Timer for regular frame capture
    rclcpp::TimerBase::SharedPtr timer_;

    // Frame counter for rate control
    size_t frame_counter_ = 0;
    size_t depth_skip_ratio_ = 1;
    
    // Configuration and components
    std::shared_ptr<DepthVision::ApplicationConfig> config_;
    std::unique_ptr<DepthVision::CameraDevice> camera_;
    std::unique_ptr<DepthVision::DepthProcessor> processor_;
};

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    
    try {
        auto node = std::make_shared<StereoDepthNode>();
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_ERROR(rclcpp::get_logger("stereo_depth_node"), "Exception: %s", e.what());
        return 1;
    }
    
    rclcpp::shutdown();
    return 0;
}