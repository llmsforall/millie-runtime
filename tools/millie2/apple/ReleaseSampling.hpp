#pragma once
#include "../ReleaseSampler.hpp"
struct ReleaseSampler : ReleaseSamplerCore<nm::J> {
 using ReleaseSamplerCore<nm::J>::ReleaseSamplerCore;
 int next(const nm::A&logits){auto values=nm::mx::contiguous(nm::fp(logits));nm::mx::eval(values);return draw(values.data<float>(),values.size());}
};
