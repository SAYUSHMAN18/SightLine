#include "../deepstream/person_box.hpp"
#include <cassert>
#include <limits>

int main(){
    sightline::PersonBox b{};
    float box[]={.5f,.5f,.5f,.25f};
    assert(sightline::person_box(box,2.f,.5f,640,480,b));
    assert(b.left==160 && b.top==180 && b.width==320 && b.height==120);
    assert(!sightline::person_box(box,-1.f,.5f,640,480,b));
    box[0]=0;
    assert(sightline::person_box(box,1.f,.5f,640,480,b) && b.left==0 && b.width==160);
    box[0]=std::numeric_limits<float>::quiet_NaN();
    assert(!sightline::person_box(box,1.f,.5f,640,480,b));
}
