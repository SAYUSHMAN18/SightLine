#include <cstring>
#include <vector>
#include "nvdsinfer_custom_impl.h"
#include "person_box.hpp"

extern "C" bool NvDsInferParseRFDETR(
    const std::vector<NvDsInferLayerInfo>& layers,
    const NvDsInferNetworkInfo& network,
    const NvDsInferParseDetectionParams& params,
    std::vector<NvDsInferObjectDetectionInfo>& output) {
    const float *boxes=nullptr, *scores=nullptr;
    if (params.perClassPreclusterThreshold.empty()) return false;
    for (const auto& layer : layers) {
        if (!layer.layerName || !layer.buffer || layer.dataType!=FLOAT) continue;
        const auto& dims=layer.inferDims;
        if (dims.numDims<2 || dims.d[dims.numDims-2]!=300) continue;
        if (!std::strcmp(layer.layerName,"pred_boxes") && dims.numElements==1200 &&
            dims.d[dims.numDims-1]==4) boxes=static_cast<const float*>(layer.buffer);
        if (!std::strcmp(layer.layerName,"logits") && dims.numElements==300*91 &&
            dims.d[dims.numDims-1]==91) scores=static_cast<const float*>(layer.buffer);
    }
    if (!boxes || !scores) return false;
    std::vector<NvDsInferObjectDetectionInfo> people;
    for (int i=0; i<300; ++i) {
        sightline::PersonBox b{};
        if (!sightline::person_box(boxes+4*i,scores[91*i+1],params.perClassPreclusterThreshold[0],
                                   network.width,network.height,b)) continue;
        NvDsInferObjectDetectionInfo obj{};
        obj.classId=0;
        obj.left=b.left;
        obj.top=b.top;
        obj.width=b.width;
        obj.height=b.height;
        obj.detectionConfidence=b.confidence;
        people.push_back(obj);
    }
    std::sort(people.begin(),people.end(),[](const auto& a,const auto& b){
        return a.detectionConfidence>b.detectionConfidence;
    });
    if (people.size()>6) people.resize(6);
    output.insert(output.end(),people.begin(),people.end());
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseRFDETR);
