#pragma once
#include <algorithm>
#include <cmath>

namespace sightline {
struct PersonBox {
    float left, top, width, height, confidence;
};

// Decode the pinned RF-DETR Nano export (normalized center/size, class 1 = person).
inline bool person_box(const float* box, float logit, float cutoff, int width, int height, PersonBox& result) {
    if (!std::isfinite(logit) || !std::isfinite(cutoff) || width <= 0 || height <= 0) return false;
    for (int i=0;i<4;++i) if (!std::isfinite(box[i])) return false;
    const float confidence = 1.0f/(1.0f+std::exp(-std::clamp(logit,-60.0f,60.0f)));
    if (confidence<cutoff) return false;
    auto bound=[](float x){return std::clamp(x,0.0f,1.0f);};
    const float left=bound(box[0]-.5f*box[2])*width;
    const float top=bound(box[1]-.5f*box[3])*height;
    const float right=bound(box[0]+.5f*box[2])*width;
    const float bottom=bound(box[1]+.5f*box[3])*height;
    if (right-left<1 || bottom-top<1) return false;
    result={left,top,right-left,bottom-top,confidence};
    return true;
}
}
