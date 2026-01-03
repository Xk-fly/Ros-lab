#include <memory>
#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include "dense_optical_flow.h"

/** imageCallback: This function is called when a new image is published. */
void imageCallback(const sensor_msgs::ImageConstPtr& msg) {
    static DenseOpticalFlow denseFlow;
    try {
        cv::Mat image = cv_bridge::toCvShare(msg, "bgr8")->image;
        denseFlow.compute(image);
    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("Could not convert from '%s' to 'bgr8'.", msg->encoding.c_str());
    }
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "optical_flow");
    ros::NodeHandle local_nh("~");
    cv::namedWindow("Dense Optical Flow", cv::WINDOW_NORMAL);
    image_transport::ImageTransport it(local_nh);
    image_transport::Subscriber sub = it.subscribe("/images_topic", 100, imageCallback);
    ros::spin();
    cv::destroyWindow("Dense Optical Flow");
    return EXIT_SUCCESS;
}

