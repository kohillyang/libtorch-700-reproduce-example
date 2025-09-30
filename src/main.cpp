#pragma warning(push, 0)
#include <torch/torch.h>
#include <torch/script.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <random>
#include <chrono>
#pragma warning(pop)
class LibTorchSegModel {
  public:
    torch::jit::script::Module module;
    torch::Device device;
    int model_input_width;
    int model_input_height;
    LibTorchSegModel(const std::string &model_path,
                     int gpuid,
                     int input_width_,
                     int input_height_) :
        model_input_width(input_width_),
        model_input_height(input_height_),
        device(torch::kCUDA, gpuid) {
        module = torch::jit::load(model_path, torch::Device(torch::kCPU));
        module.eval();
        module.to(device);
    }
    void forward(float scoreThreshold) {
        c10::InferenceMode guard;
        // 将图像拷贝至GPU
        auto input = torch::zeros({1, 1024, 1024, 3},
                                  c10::TensorOptions()    //
                                    .device(this->device) //
                                    .dtype(torch::kUInt8));
        input = input.permute({0, 3, 1, 2});
        input = torch::upsample_nearest2d(
          input, torch::IntArrayRef({model_input_height, model_input_width}));
        input = input.to(torch::kFloat32);
        input = input.mul_(1.0 / 255.0);
        torch::Tensor mean = torch::tensor({0.485, 0.456, 0.406}).view({1, 3, 1, 1}).to(device);
        torch::Tensor std = torch::tensor({0.229, 0.224, 0.225}).view({1, 3, 1, 1}).to(device);
        torch::Tensor normalized = (input - mean) / std;
        float logitsThreshold = -1 * std::log(1 / scoreThreshold - 1);
        {
            auto e = cudaDeviceSynchronize();
            if (e != 0) {
                throw std::runtime_error(std::string("cudaDeviceSynchronize failed with code {}")
                                         + std::to_string(e));
            }
        }
        torch::Tensor outputs = module.forward({normalized}).toTensor();
        outputs = (outputs > logitsThreshold).to(torch::kUInt8).mul_(255).contiguous();
        outputs = torch::upsample_nearest2d(outputs, torch::IntArrayRef({1024, 1024}));

        {
            auto e = cudaDeviceSynchronize();
            if (e != 0) {
                throw std::runtime_error(std::string("cudaDeviceSynchronize failed with code {}")
                                         + std::to_string(e));
            }
        }
    }
};

int main() {
    LibTorchSegModel model(R"(C:\AOI\moxing\3030\3030_shang_qiu_20250704.pt)", 0, 1024, 1024);
    auto fn = [&]() {
        while (1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            try {
                model.forward(.5);
                auto e = cudaStreamSynchronize(0);
                if (e != decltype(e)::cudaSuccess) {
                    std::cerr << e << std::endl;
                    break;
                }

            } catch (std::exception &e) {
                std::cerr << e.what() << std::endl;
                break;
            }
        }
    };
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(1, 10000000);
    auto fn1 = [&]() {
        while (true) {
            int64_t s = dis(gen);
            auto device = torch::Device(torch::kCUDA);
            {
                auto e = cudaStreamSynchronize(0);
                if (e != decltype(e)::cudaSuccess) {
                    std::cerr << e << std::endl;
                    break;
                }
            }
            std::vector<torch::Tensor> tensors;
            for (int i = 0; i < 100; ++i) {
                auto input = torch::zeros({s},
                                          torch::TensorOptions() //
                                            .device(device)      //
                                            .dtype(torch::kUInt8));
                tensors.push_back(input);
            }
        }
    };
    std::vector<std::thread> threads;
    for (size_t idx = 0; idx < 4; idx++) {
        threads.emplace_back(fn);
    }
    threads.emplace_back(fn1);
    threads.emplace_back(fn1);
    threads.emplace_back(fn1);
    threads.emplace_back(fn1);
    for (auto &t : threads) {
        t.join();
    }
    return 0;
}