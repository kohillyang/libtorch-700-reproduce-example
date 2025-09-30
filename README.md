# LibTorch CUDA Memory Access Bug Reproduction

This is a minimal test case to reproduce a CUDA illegal memory access error when running LibTorch models concurrently with memory allocation operations.

## Build Instructions

```bash
cmake .. -G"Visual Studio 16 2019"
cmake --build . --target ALL_BUILD --config RelWithDebInfo --verbose
.\RelWithDebInfo\libtorch-example.exe
```

## Bug Description

The program creates multiple threads:
- 4 threads running model inference with a TorchScript model
- 4 threads performing random tensor allocations on GPU

After a few iterations, the program consistently crashes with:
```
RuntimeError: CUDA error: an illegal memory access was encountered
```

## Expected Behavior
The program should run without memory access violations when multiple threads are performing GPU operations simultaneously.

## Actual Behavior
The program crashes with CUDA illegal memory access errors, suggesting a potential race condition or memory corruption in LibTorch's CUDA memory management.

## Environment
- Visual Studio 2019
- LibTorch('2.0.1+cu117')  (version from PyTorch pip package)

## Root Cause Analysis
This appears to be a thread safety issue in LibTorch's CUDA memory allocator. When multiple threads simultaneously:
1. Perform model inference operations
2. Allocate/deallocate GPU tensors

The CUDA memory allocator seems to have race conditions that lead to illegal memory access.

## Reproduction Steps
1. Build and run the example
2. Observe the "700" outputs (indicating error codes from CUDA stream synchronization)
3. Wait for the crash with "CUDA error: an illegal memory access was encountered"

## Key Code Patterns That Trigger the Bug
- Multiple threads calling `module.forward()` concurrently
- Concurrent GPU tensor allocations with `torch::zeros()` on CUDA device
- Mix of inference operations and random memory allocations

## Error Output Sample
```bash
(base) PS C:\Users\kohill\Desktop\workspace\libtorch-700-reproduce-example\build> .\RelWithDebInfo\libtorch-example.exe
700
700
700
700
[W C:\actions-runner\_work\pytorch\pytorch\builder\windows\pytorch\third_party\nvfuser\csrc\manager.cpp:340] Warning: FALLBACK path has been taken inside: torch::jit::fuser::cuda::runCudaFusionGroup. This is an indication that codegen Failed for some reason.
To debug try disable codegen fallback path via setting the env variable `export PYTORCH_NVFUSER_DISABLE=fallback`
 (function runCudaFusionGroup)
[W C:\actions-runner\_work\pytorch\pytorch\builder\windows\pytorch\third_party\nvfuser\csrc\manager.cpp:340] Warning: FALLBACK path has been taken inside: torch::jit::fuser::cuda::runCudaFusionGroup. This is an indication that codegen Failed for some reason.
To debug try disable codegen fallback path via setting the env variable `export PYTORCH_NVFUSER_DISABLE=fallback`
 (function runCudaFusionGroup)
[W C:\actions-runner\_work\pytorch\pytorch\builder\windows\pytorch\third_party\nvfuser\csrc\manager.cpp:340] Warning: FALLBACK path has been taken inside: torch::jit::fuser::cuda::runCudaFusionGroup. This is an indication that codegen Failed for some reason.
To debug try disable codegen fallback path via setting the env variable `export PYTORCH_NVFUSER_DISABLE=fallback`
 (function runCudaFusionGroup)
[W C:\actions-runner\_work\pytorch\pytorch\builder\windows\pytorch\third_party\nvfuser\csrc\manager.cpp:340] Warning: FALLBACK path has been taken inside: torch::jit::fuser::cuda::runCudaFusionGroup. This is an indication that codegen Failed for some reason.
To debug try disable codegen fallback path via setting the env variable `export PYTORCH_NVFUSER_DISABLE=fallback`
 (function runCudaFusionGroup)
The following operation failed in the TorchScript interpreter.
Traceback of TorchScript (most recent call last):
RuntimeError: The following operation failed in the TorchScript interpreter.
Traceback of TorchScript, serialized code (most recent call last):
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_850.py", line 20, in fallback_cuda_fuser
    segment = self.segment
    detail = self.detail
    _0 = (bga).forward((detail).forward(x, ), (segment).forward(x, ), )
                                               ~~~~~~~~~~~~~~~~ <--- HERE
    return (head).forward(_0, )
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_757.py", line 18, in forward
    S3 = self.S3
    S1S2 = self.S1S2
    _0 = (S4).forward((S3).forward((S1S2).forward(x, ), ), )
                       ~~~~~~~~~~~ <--- HERE
    _1 = (S5_5).forward((S5_4).forward(_0, ), )
    return _1
  File "code/__torch__/torch/nn/modules/container/___torch_mangle_650.py", line 12, in forward
    _1 = getattr(self, "1")
    _0 = getattr(self, "0")
    _2 = (_1).forward((_0).forward(argument_1, ), )
                       ~~~~~~~~~~~ <--- HERE
    return _2
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_636.py", line 22, in forward
    _0 = (dwconv1).forward((conv1).forward(argument_1, ), )
    _1 = (conv2).forward((dwconv2).forward(_0, ), )
    input = torch.add(_1, (shortcut).forward(argument_1, ))
            ~~~~~~~~~ <--- HERE
    return (relu).forward(input, )

Traceback of TorchScript, original code (most recent call last):
app\torch_src\models\bisenetv2_changed.py(187): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\nn\modules\container.py(217): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(215): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(332): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\jit\_trace.py(1088): trace_module
torch\jit\_trace.py(820): trace
app\torch_src\utils\utils.py(403): export2torchscript
app\services\model_service.py(893): export_model_service
app\api\model_endpoints.py(442): output_model
fastapi\routing.py(212): run_endpoint_function
fastapi\routing.py(301): app
starlette\routing.py(73): app
starlette\_exception_handler.py(51): wrapped_app
starlette\routing.py(76): app
starlette\routing.py(288): handle
starlette\routing.py(735): app
starlette\routing.py(715): __call__
starlette\_exception_handler.py(51): wrapped_app
starlette\middleware\exceptions.py(62): __call__
starlette\middleware\cors.py(144): simple_response
starlette\middleware\cors.py(93): __call__
starlette\middleware\errors.py(165): __call__
starlette\applications.py(113): __call__
fastapi\applications.py(1054): __call__
uvicorn\middleware\proxy_headers.py(60): __call__
uvicorn\protocols\http\h11_impl.py(406): run_asgi
asyncio\events.py(80): _run
asyncio\base_events.py(1909): _run_once
asyncio\base_events.py(603): run_forever
asyncio\windows_events.py(321): run_forever
asyncio\base_events.py(636): run_until_complete
asyncio\runners.py(44): run
uvicorn\server.py(65): run
uvicorn\main.py(579): run
run.py(800): run_app
run.py(820): <module>
RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.



The following operation failed in the TorchScript interpreter.
Traceback of TorchScript (most recent call last):
RuntimeError: The following operation failed in the TorchScript interpreter.
Traceback of TorchScript, serialized code (most recent call last):
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_850.py", line 20, in fallback_cuda_fuser
    segment = self.segment
    detail = self.detail
    _0 = (bga).forward((detail).forward(x, ), (segment).forward(x, ), )
                                               ~~~~~~~~~~~~~~~~ <--- HERE
    return (head).forward(_0, )
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_757.py", line 18, in forward
    S3 = self.S3
    S1S2 = self.S1S2
    _0 = (S4).forward((S3).forward((S1S2).forward(x, ), ), )
                       ~~~~~~~~~~~ <--- HERE
    _1 = (S5_5).forward((S5_4).forward(_0, ), )
    return _1
  File "code/__torch__/torch/nn/modules/container/___torch_mangle_650.py", line 12, in forward
    _1 = getattr(self, "1")
    _0 = getattr(self, "0")
    _2 = (_1).forward((_0).forward(argument_1, ), )
                       ~~~~~~~~~~~ <--- HERE
    return _2
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_636.py", line 22, in forward
    _0 = (dwconv1).forward((conv1).forward(argument_1, ), )
    _1 = (conv2).forward((dwconv2).forward(_0, ), )
    input = torch.add(_1, (shortcut).forward(argument_1, ))
            ~~~~~~~~~ <--- HERE
    return (relu).forward(input, )

Traceback of TorchScript, original code (most recent call last):
app\torch_src\models\bisenetv2_changed.py(187): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\nn\modules\container.py(217): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(215): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(332): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\jit\_trace.py(1088): trace_module
torch\jit\_trace.py(820): trace
app\torch_src\utils\utils.py(403): export2torchscript
app\services\model_service.py(893): export_model_service
app\api\model_endpoints.py(442): output_model
fastapi\routing.py(212): run_endpoint_function
fastapi\routing.py(301): app
starlette\routing.py(73): app
starlette\_exception_handler.py(51): wrapped_app
starlette\routing.py(76): app
starlette\routing.py(288): handle
starlette\routing.py(735): app
starlette\routing.py(715): __call__
starlette\_exception_handler.py(51): wrapped_app
starlette\middleware\exceptions.py(62): __call__
starlette\middleware\cors.py(144): simple_response
starlette\middleware\cors.py(93): __call__
starlette\middleware\errors.py(165): __call__
starlette\applications.py(113): __call__
fastapi\applications.py(1054): __call__
uvicorn\middleware\proxy_headers.py(60): __call__
uvicorn\protocols\http\h11_impl.py(406): run_asgi
asyncio\events.py(80): _run
asyncio\base_events.py(1909): _run_once
asyncio\base_events.py(603): run_forever
asyncio\windows_events.py(321): run_forever
asyncio\base_events.py(636): run_until_complete
asyncio\runners.py(44): run
uvicorn\server.py(65): run
uvicorn\main.py(579): run
run.py(800): run_app
run.py(820): <module>
RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.



The following operation failed in the TorchScript interpreter.
Traceback of TorchScript (most recent call last):
RuntimeError: The following operation failed in the TorchScript interpreter.
Traceback of TorchScript, serialized code (most recent call last):
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_850.py", line 20, in fallback_cuda_fuser
    segment = self.segment
    detail = self.detail
    _0 = (bga).forward((detail).forward(x, ), (segment).forward(x, ), )
                                               ~~~~~~~~~~~~~~~~ <--- HERE
    return (head).forward(_0, )
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_757.py", line 18, in forward
    S3 = self.S3
    S1S2 = self.S1S2
    _0 = (S4).forward((S3).forward((S1S2).forward(x, ), ), )
                       ~~~~~~~~~~~ <--- HERE
    _1 = (S5_5).forward((S5_4).forward(_0, ), )
    return _1
  File "code/__torch__/torch/nn/modules/container/___torch_mangle_650.py", line 12, in forward
    _1 = getattr(self, "1")
    _0 = getattr(self, "0")
    _2 = (_1).forward((_0).forward(argument_1, ), )
                       ~~~~~~~~~~~ <--- HERE
    return _2
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_636.py", line 22, in forward
    _0 = (dwconv1).forward((conv1).forward(argument_1, ), )
    _1 = (conv2).forward((dwconv2).forward(_0, ), )
    input = torch.add(_1, (shortcut).forward(argument_1, ))
            ~~~~~~~~~ <--- HERE
    return (relu).forward(input, )

Traceback of TorchScript, original code (most recent call last):
app\torch_src\models\bisenetv2_changed.py(187): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\nn\modules\container.py(217): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(215): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(332): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\jit\_trace.py(1088): trace_module
torch\jit\_trace.py(820): trace
app\torch_src\utils\utils.py(403): export2torchscript
app\services\model_service.py(893): export_model_service
app\api\model_endpoints.py(442): output_model
fastapi\routing.py(212): run_endpoint_function
fastapi\routing.py(301): app
starlette\routing.py(73): app
starlette\_exception_handler.py(51): wrapped_app
starlette\routing.py(76): app
starlette\routing.py(288): handle
starlette\routing.py(735): app
starlette\routing.py(715): __call__
starlette\_exception_handler.py(51): wrapped_app
starlette\middleware\exceptions.py(62): __call__
starlette\middleware\cors.py(144): simple_response
starlette\middleware\cors.py(93): __call__
starlette\middleware\errors.py(165): __call__
starlette\applications.py(113): __call__
fastapi\applications.py(1054): __call__
uvicorn\middleware\proxy_headers.py(60): __call__
uvicorn\protocols\http\h11_impl.py(406): run_asgi
asyncio\events.py(80): _run
asyncio\base_events.py(1909): _run_once
asyncio\base_events.py(603): run_forever
asyncio\windows_events.py(321): run_forever
asyncio\base_events.py(636): run_until_complete
asyncio\runners.py(44): run
uvicorn\server.py(65): run
uvicorn\main.py(579): run
run.py(800): run_app
run.py(820): <module>
RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.



The following operation failed in the TorchScript interpreter.
Traceback of TorchScript (most recent call last):
RuntimeError: The following operation failed in the TorchScript interpreter.
Traceback of TorchScript, serialized code (most recent call last):
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_850.py", line 20, in fallback_cuda_fuser
    segment = self.segment
    detail = self.detail
    _0 = (bga).forward((detail).forward(x, ), (segment).forward(x, ), )
                                               ~~~~~~~~~~~~~~~~ <--- HERE
    return (head).forward(_0, )
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_757.py", line 18, in forward
    S3 = self.S3
    S1S2 = self.S1S2
    _0 = (S4).forward((S3).forward((S1S2).forward(x, ), ), )
                       ~~~~~~~~~~~ <--- HERE
    _1 = (S5_5).forward((S5_4).forward(_0, ), )
    return _1
  File "code/__torch__/torch/nn/modules/container/___torch_mangle_650.py", line 12, in forward
    _1 = getattr(self, "1")
    _0 = getattr(self, "0")
    _2 = (_1).forward((_0).forward(argument_1, ), )
                       ~~~~~~~~~~~ <--- HERE
    return _2
  File "code/__torch__/app/torch_src/models/bisenetv2_changed/___torch_mangle_636.py", line 22, in forward
    _0 = (dwconv1).forward((conv1).forward(argument_1, ), )
    _1 = (conv2).forward((dwconv2).forward(_0, ), )
    input = torch.add(_1, (shortcut).forward(argument_1, ))
            ~~~~~~~~~ <--- HERE
    return (relu).forward(input, )

Traceback of TorchScript, original code (most recent call last):
app\torch_src\models\bisenetv2_changed.py(187): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\nn\modules\container.py(217): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(215): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
app\torch_src\models\bisenetv2_changed.py(332): forward
torch\nn\modules\module.py(1522): _slow_forward
torch\nn\modules\module.py(1541): _call_impl
torch\nn\modules\module.py(1532): _wrapped_call_impl
torch\jit\_trace.py(1088): trace_module
torch\jit\_trace.py(820): trace
app\torch_src\utils\utils.py(403): export2torchscript
app\services\model_service.py(893): export_model_service
app\api\model_endpoints.py(442): output_model
fastapi\routing.py(212): run_endpoint_function
fastapi\routing.py(301): app
starlette\routing.py(73): app
starlette\_exception_handler.py(51): wrapped_app
starlette\routing.py(76): app
starlette\routing.py(288): handle
starlette\routing.py(735): app
starlette\routing.py(715): __call__
starlette\_exception_handler.py(51): wrapped_app
starlette\middleware\exceptions.py(62): __call__
starlette\middleware\cors.py(144): simple_response
starlette\middleware\cors.py(93): __call__
starlette\middleware\errors.py(165): __call__
starlette\applications.py(113): __call__
fastapi\applications.py(1054): __call__
uvicorn\middleware\proxy_headers.py(60): __call__
uvicorn\protocols\http\h11_impl.py(406): run_asgi
asyncio\events.py(80): _run
asyncio\base_events.py(1909): _run_once
asyncio\base_events.py(603): run_forever
asyncio\windows_events.py(321): run_forever
asyncio\base_events.py(636): run_until_complete
asyncio\runners.py(44): run
uvicorn\server.py(65): run
uvicorn\main.py(579): run
run.py(800): run_app
run.py(820): <module>
RuntimeError: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1.
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions
```