#include "dense_optical_flow.h"

DenseOpticalFlow::DenseOpticalFlow() : initialized_(false) {}

void DenseOpticalFlow::initialize(const cv::Mat& frame) {
    cv::cvtColor(frame, prev_gray_, cv::COLOR_BGR2GRAY);
    initialized_ = true;
}

void DenseOpticalFlow::compute(const cv::Mat& frame) {
    cv::Mat gray, flow;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    if (!initialized_) {
        initialize(frame);
    }
    cv::calcOpticalFlowFarneback(prev_gray_, gray, flow, 0.5, 3, 15, 3, 5, 1.2, 0);
    prev_gray_ = gray.clone();
    show(flow,frame);
}

void DenseOpticalFlow::show(const cv::Mat& flow, const cv::Mat& original) const {
    cv::Mat output;
    original.copyTo(output);

    const int step = 20; 
    for (int y = 0; y < flow.rows; y += step) {
        for (int x = 0; x < flow.cols; x += step) {
            const cv::Point2f flow_at_xy = flow.at<cv::Point2f>(y, x);
            cv::Point start_point(x, y);
            cv::Point end_point(x + static_cast<int>(flow_at_xy.x), 
                                            y + static_cast<int>(flow_at_xy.y));
            cv::circle(output, start_point, 1, cv::Scalar(0, 255, 0), -1);
            cv::line(output, start_point, end_point, cv::Scalar(0, 255, 0), 1);
        }
    }
    cv::imshow("Dense Optical Flow",output);
    cv::waitKey(1);
}

