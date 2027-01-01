// a2f-cli: Audio2Face-3D v3.0 on a whole line of speech. Built inside the SDK tree (samples/a2f-cli) from its sample-a2f-executor and
// the blendshape-solve bundle, so it builds with the SDK's own flags.
//   a2f-cli <model.json> <audio.f32> <emotion.txt> <identity 0-2> <outDir>
// audio.f32: raw little-endian float32, mono, 16 kHz. emotion.txt: one line per key, "sample e0 .. e9" (sample = seconds * 16000).
// Writes outDir/weights.f32 (frames x weightCount: skin poses then tongue poses), jaw.f32, eyes.f32 and outDir/meta.json.
#include "audio2face/audio2face.h"
#include "audio2x/cuda_utils.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#define CHECK_RESULT(func)                                                                    \
  {                                                                                           \
    std::error_code error = (func);                                                           \
    if (error) {                                                                              \
      std::cerr << "Error (" << __LINE__ << "): " << #func << ", Reason: " << error.message() << std::endl; \
      std::exit(1);                                                                           \
    }                                                                                         \
  }
#define CHECK_CUDA(call)                                                                      \
  {                                                                                           \
    cudaError_t e = (call);                                                                   \
    if (e != cudaSuccess) {                                                                   \
      std::cerr << "CUDA error (" << __LINE__ << "): " << cudaGetErrorString(e) << std::endl; \
      std::exit(1);                                                                           \
    }                                                                                         \
  }

struct Destroyer {
  template <typename T> void operator()(T* obj) const { obj->Destroy(); }
};

struct Frames {
  std::vector<float> weights, jaw, eyes;
  std::vector<float> currentJaw, currentEyes;
  std::size_t count{0};
  std::size_t weightCount{0};
};

static std::vector<float> readFloats(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) { std::cerr << "Cannot read " << path << std::endl; std::exit(1); }
  const auto bytes = static_cast<std::size_t>(file.tellg());
  file.seekg(0);
  std::vector<float> data(bytes / sizeof(float));
  file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
  return data;
}

static void copyToHost(std::vector<float>& host, const nva2x::DeviceTensorFloatConstView& view, cudaStream_t stream) {
  host.resize(view.Size());
  if (view.Size() == 0) return;
  CHECK_CUDA(cudaMemcpyAsync(host.data(), view.Data(), view.Size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

// Runs first for each frame (the solver wrapper forwards the geometry results): jaw and eyes are taken here.
static bool onGeometry(void* userdata, const nva2f::IGeometryExecutor::Results& results) {
  auto& frames = *static_cast<Frames*>(userdata);
  copyToHost(frames.currentJaw, results.jawTransform, results.jawCudaStream);
  copyToHost(frames.currentEyes, results.eyesRotation, results.eyesCudaStream);
  return true;
}

// Then the solved weights of the same frame.
static bool onWeights(void* userdata, const nva2f::IBlendshapeExecutor::DeviceResults& results) {
  auto& frames = *static_cast<Frames*>(userdata);
  std::vector<float> weights;
  copyToHost(weights, results.weights, results.cudaStream);
  frames.weightCount = weights.size();
  frames.weights.insert(frames.weights.end(), weights.begin(), weights.end());
  frames.jaw.insert(frames.jaw.end(), frames.currentJaw.begin(), frames.currentJaw.end());
  frames.eyes.insert(frames.eyes.end(), frames.currentEyes.begin(), frames.currentEyes.end());
  frames.count++;
  return true;
}

static void writeFloats(const std::string& path, const std::vector<float>& data) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
}

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "usage: a2f-cli <model.json> <audio.f32> <emotion.txt> <identity> <outDir>" << std::endl;
    return 2;
  }
  const std::string modelPath = argv[1], audioPath = argv[2], emotionPath = argv[3], outDir = argv[5];
  const std::size_t identity = static_cast<std::size_t>(std::atoi(argv[4]));

  CHECK_RESULT(nva2x::SetCudaDeviceIfNeeded(0));
  // One track, every part (skin, tongue, jaw, eyes), solved on the GPU, fixed noise so a line renders the same each time.
  std::unique_ptr<nva2f::IBlendshapeExecutorBundle, Destroyer> bundle(nva2f::ReadDiffusionBlendshapeSolveExecutorBundle(
      1, modelPath.c_str(), nva2f::IGeometryExecutor::ExecutionOption::All, true, identity, true, nullptr, nullptr));
  if (!bundle) { std::cerr << "Cannot create the Audio2Face executor from " << modelPath << std::endl; return 1; }

  Frames frames;
  auto& executor = bundle->GetExecutor();
  // The SDK's blendshape wrapper resets the geometry executor to Skin|Tongue
  // while constructing its solvers. Restore the requested eye and jaw outputs.
  nva2f::IGeometryExecutor* geometryExecutor = nullptr;
  CHECK_RESULT(nva2f::GetExecutorGeometryExecutor(executor, &geometryExecutor));
  if (!geometryExecutor) { std::cerr << "Cannot access the geometry executor" << std::endl; return 1; }
  CHECK_RESULT(geometryExecutor->SetExecutionOption(nva2f::IGeometryExecutor::ExecutionOption::All));
  if (geometryExecutor->GetExecutionOption() != nva2f::IGeometryExecutor::ExecutionOption::All) {
    std::cerr << "Geometry executor did not enable all outputs" << std::endl; return 1;
  }
  CHECK_RESULT(nva2f::SetExecutorGeometryResultsCallback(executor, onGeometry, &frames));
  CHECK_RESULT(executor.SetResultsCallback(static_cast<nva2f::IBlendshapeExecutor::device_results_callback_t>(onWeights), &frames));

  const auto audio = readFloats(audioPath.c_str());
  if (audio.empty()) { std::cerr << "The audio is empty" << std::endl; return 1; }
  auto stream = bundle->GetCudaStream().Data();

  // Emotion keys: strictly increasing samples, the first at 0, the last held past the end of the audio.
  auto& emotions = bundle->GetEmotionAccumulator(0);
  const std::size_t size = emotions.GetEmotionSize();
  std::vector<std::pair<std::int64_t, std::vector<float>>> keys;
  {
    std::ifstream file(emotionPath);
    std::string line;
    while (std::getline(file, line)) {
      std::istringstream in(line);
      double sample;
      if (!(in >> sample)) continue;
      std::vector<float> values(size, 0.0f);
      for (auto& v : values) in >> v;
      keys.emplace_back(static_cast<std::int64_t>(sample), values);
    }
  }
  if (keys.empty()) keys.emplace_back(0, std::vector<float>(size, 0.0f));
  if (keys.front().first > 0) keys.insert(keys.begin(), {0, keys.front().second});
  keys.emplace_back(static_cast<std::int64_t>(audio.size()) + 32000, keys.back().second);
  std::int64_t last = -1;
  for (const auto& key : keys) {
    if (key.first <= last) continue;
    CHECK_RESULT(emotions.Accumulate(key.first, nva2x::HostTensorFloatConstView{key.second.data(), key.second.size()}, stream));
    last = key.first;
  }
  CHECK_RESULT(emotions.Close());

  auto& accumulator = bundle->GetAudioAccumulator(0);
  CHECK_RESULT(accumulator.Accumulate(nva2x::HostTensorFloatConstView{audio.data(), audio.size()}, stream));
  CHECK_RESULT(accumulator.Close());

  while (nva2x::GetNbReadyTracks(executor) > 0) {
    CHECK_RESULT(executor.Execute(nullptr));
  }
  CHECK_RESULT(executor.Wait(0));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  if (frames.count && (frames.eyes.size() != frames.count * 6 || frames.jaw.size() != frames.count * 16)) {
    std::cerr << "Incomplete geometry output: expected six eye rotations and sixteen jaw values per frame" << std::endl;
    return 1;
  }
  writeFloats(outDir + "/weights.f32", frames.weights);
  writeFloats(outDir + "/jaw.f32", frames.jaw);
  writeFloats(outDir + "/eyes.f32", frames.eyes);
  std::ofstream meta(outDir + "/meta.json");
  meta << "{\"frames\":" << frames.count << ",\"weightCount\":" << frames.weightCount
       << ",\"jawSize\":" << (frames.count ? frames.jaw.size() / frames.count : 0)
       << ",\"eyesSize\":" << (frames.count ? frames.eyes.size() / frames.count : 0) << "}" << std::endl;
  std::cout << "frames " << frames.count << std::endl;
  return frames.count ? 0 : 1;
}
