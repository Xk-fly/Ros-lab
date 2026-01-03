#ifndef DENSE_OPTICAL_FLOW_H
#define DENSE_OPTICAL_FLOW_H

#include <opencv2/opencv.hpp>

class DenseOpticalFlow {
public:

    DenseOpticalFlow();

    void compute(const cv::Mat& frame);

    void show(const cv::Mat& flow, const cv::Mat& original) const;

private:

    void initialize(const cv::Mat& frame);

    cv::Mat prev_gray_; 
    bool initialized_; 
};

#endif 

