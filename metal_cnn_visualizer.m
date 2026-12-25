#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <math.h>

// Metal Shading Language (MSL) source code
static const char *metalSource = 
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"// 1. Conv2D Kernel (C_in -> C_out, KxK kernel, stride 1, padding 1)\n"
"kernel void conv2d_kernel(\n"
"    device const float *input        [[buffer(0)]],\n"
"    device const float *weights      [[buffer(1)]],\n"
"    device const float *bias         [[buffer(2)]],\n"
"    device float *output             [[buffer(3)]],\n"
"    constant uint &inChannels        [[buffer(4)]],\n"
"    constant uint &outChannels       [[buffer(5)]],\n"
"    constant uint &height            [[buffer(6)]],\n"
"    constant uint &width             [[buffer(7)]],\n"
"    constant uint &kernelSize        [[buffer(8)]],\n"
"    uint3 threadPos [[thread_position_in_grid]])\n"
"{\n"
"    uint out_x = threadPos.x;\n"
"    uint out_y = threadPos.y;\n"
"    uint out_c = threadPos.z;\n"
"    if (out_x >= width || out_y >= height || out_c >= outChannels) return;\n"
"\n"
"    int pad = kernelSize / 2;\n"
"    float sum = bias[out_c];\n"
"\n"
"    for (uint ic = 0; ic < inChannels; ic++) {\n"
"        for (int ky = 0; ky < (int)kernelSize; ky++) {\n"
"            for (int kx = 0; kx < (int)kernelSize; kx++) {\n"
"                int in_x = (int)out_x + kx - pad;\n"
"                int in_y = (int)out_y + ky - pad;\n"
"                float val = 0.0f;\n"
"                if (in_x >= 0 && in_x < (int)width && in_y >= 0 && in_y < (int)height) {\n"
"                    uint in_idx = ic * (height * width) + (uint)in_y * width + (uint)in_x;\n"
"                    val = input[in_idx];\n"
"                }\n"
"                uint w_idx = out_c * (inChannels * kernelSize * kernelSize) +\n"
"                             ic * (kernelSize * kernelSize) +\n"
"                             (uint)ky * kernelSize + (uint)kx;\n"
"                sum += val * weights[w_idx];\n"
"            }\n"
"        }\n"
"    }\n"
"    uint out_idx = out_c * (height * width) + out_y * width + out_x;\n"
"    output[out_idx] = sum;\n"
"}\n"
"\n"
"// 2. ReLU Kernel: f(x) = max(0, x)\n"
"kernel void relu_kernel(\n"
"    device float *data [[buffer(0)]],\n"
"    uint id [[thread_position_in_grid]])\n"
"{\n"
"    data[id] = max(0.0f, data[id]);\n"
"}\n"
"\n"
"// 3. Max Pooling 2x2 Kernel (stride 2)\n"
"kernel void maxpool2d_kernel(\n"
"    device const float *input  [[buffer(0)]],\n"
"    device float *output       [[buffer(1)]],\n"
"    constant uint &channels    [[buffer(2)]],\n"
"    constant uint &inH         [[buffer(3)]],\n"
"    constant uint &inW         [[buffer(4)]],\n"
"    uint3 threadPos [[thread_position_in_grid]])\n"
"{\n"
"    uint out_x = threadPos.x;\n"
"    uint out_y = threadPos.y;\n"
"    uint c = threadPos.z;\n"
"    uint outW = inW / 2;\n"
"    uint outH = inH / 2;\n"
"    if (out_x >= outW || out_y >= outH || c >= channels) return;\n"
"\n"
"    uint in_x0 = out_x * 2;\n"
"    uint in_y0 = out_y * 2;\n"
"    uint base_idx = c * (inH * inW);\n"
"\n"
"    float m00 = input[base_idx + in_y0 * inW + in_x0];\n"
"    float m01 = (in_x0 + 1 < inW) ? input[base_idx + in_y0 * inW + (in_x0 + 1)] : -1e9f;\n"
"    float m10 = (in_y0 + 1 < inH) ? input[base_idx + (in_y0 + 1) * inW + in_x0] : -1e9f;\n"
"    float m11 = (in_x0 + 1 < inW && in_y0 + 1 < inH) ? input[base_idx + (in_y0 + 1) * inW + (in_x0 + 1)] : -1e9f;\n"
"\n"
"    float maxVal = max(max(m00, m01), max(m10, m11));\n"
"    output[c * (outH * outW) + out_y * outW + out_x] = maxVal;\n"
"}\n"
"\n"
"// 4. Fully Connected (Dense) Kernel: y = Wx + b\n"
"kernel void dense_kernel(\n"
"    device const float *inVec   [[buffer(0)]],\n"
"    device const float *weights [[buffer(1)]], // shape [outFeatures, inFeatures]\n"
"    device const float *bias    [[buffer(2)]],\n"
"    device float *output        [[buffer(3)]],\n"
"    constant uint &inDim        [[buffer(4)]],\n"
"    uint outIdx [[thread_position_in_grid]])\n"
"{\n"
"    float sum = bias[outIdx];\n"
"    for (uint i = 0; i < inDim; i++) {\n"
"        sum += inVec[i] * weights[outIdx * inDim + i];\n"
"    }\n"
"    output[outIdx] = sum;\n"
"}\n";

void printHeader(const char *title) {
    printf("\n\033[1;36m======================================================================\033[0m\n");
    printf("\033[1;33m>>> %s\033[0m\n", title);
    printf("\033[1;36m======================================================================\033[0m\n");
}

void printSubHeader(const char *title) {
    printf("\n\033[1;32m--- %s ---\033[0m\n", title);
}

void printMatrix(const float *data, int H, int W, const char *name) {
    printf("\033[1;37m[%s] Shape: (%d x %d)\033[0m\n", name, H, W);
    for (int y = 0; y < H; y++) {
        printf("  [");
        for (int x = 0; x < W; x++) {
            float v = data[y * W + x];
            if (v > 0.66f) {
                printf("\033[1;31m%5.2f\033[0m ", v);
            } else if (v > 0.33f) {
                printf("\033[1;33m%5.2f\033[0m ", v);
            } else if (v > 0.001f) {
                printf("\033[1;34m%5.2f\033[0m ", v);
            } else if (v < -0.001f) {
                printf("\033[1;35m%5.2f\033[0m ", v);
            } else {
                printf("\033[90m%5.2f\033[0m ", v);
            }
        }
        printf("]\n");
    }
}

void printAsciiMap(const float *data, int H, int W, const char *label) {
    printf("\033[1;35mBản đồ biểu diễn trực quan '%s':\033[0m\n", label);
    const char *shades = " .:-=+*#%@";
    int numShades = 10;
    
    float minV = data[0], maxV = data[0];
    for (int i = 0; i < H * W; i++) {
        if (data[i] < minV) minV = data[i];
        if (data[i] > maxV) maxV = data[i];
    }
    float range = (maxV - minV > 1e-5f) ? (maxV - minV) : 1.0f;

    for (int y = 0; y < H; y++) {
        printf("  |");
        for (int x = 0; x < W; x++) {
            float norm = (data[y * W + x] - minV) / range;
            int idx = (int)(norm * (numShades - 1));
            if (idx < 0) idx = 0;
            if (idx >= numShades) idx = numShades - 1;
            char c = shades[idx];
            if (c == '@' || c == '%') {
                printf("\033[1;32m%c%c\033[0m", c, c);
            } else if (c == '#' || c == '*') {
                printf("\033[1;33m%c%c\033[0m", c, c);
            } else {
                printf("\033[90m%c%c\033[0m", c, c);
            }
        }
        printf("|\n");
    }
}

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        printHeader("APPLE METAL GPU - TRỰC QUAN HÓA TOÀN TRÌNH CNN XỬ LÝ ẢNH");

        // 1. Initialize Metal Device & Command Queue
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            NSLog(@"Metal is not supported on this Mac.");
            return 1;
        }
        printf("  Apple Silicon Metal Device: \033[1;32m%s\033[0m\n", [[device name] UTF8String]);
        printf("  Đang khởi tạo Metal Command Queue và biên dịch Metal Shading Language (MSL)...\n");

        id<MTLCommandQueue> commandQueue = [device newCommandQueue];

        // 2. Compile Metal Compute Pipelines
        NSError *error = nil;
        NSString *mslCode = [NSString stringWithUTF8String:metalSource];
        id<MTLLibrary> library = [device newLibraryWithSource:mslCode options:nil error:&error];
        if (error) {
            NSLog(@"Compile Error: %@", error);
            return 1;
        }

        id<MTLFunction> convFunc = [library newFunctionWithName:@"conv2d_kernel"];
        id<MTLFunction> reluFunc = [library newFunctionWithName:@"relu_kernel"];
        id<MTLFunction> poolFunc = [library newFunctionWithName:@"maxpool2d_kernel"];
        id<MTLFunction> denseFunc = [library newFunctionWithName:@"dense_kernel"];

        id<MTLComputePipelineState> convPipeline = [device newComputePipelineStateWithFunction:convFunc error:&error];
        id<MTLComputePipelineState> reluPipeline = [device newComputePipelineStateWithFunction:reluFunc error:&error];
        id<MTLComputePipelineState> poolPipeline = [device newComputePipelineStateWithFunction:poolFunc error:&error];
        id<MTLComputePipelineState> densePipeline = [device newComputePipelineStateWithFunction:denseFunc error:&error];

        printf("  Đã khởi tạo thành công 4 Metal Compute Pipelines trên GPU:\n");
        printf("    1. conv2d_kernel     -> Tích chập 2D song song trên luồng tính toán Metal\n");
        printf("    2. relu_kernel       -> Kích hoạt phi tuyến tính f(x) = max(0, x)\n");
        printf("    3. maxpool2d_kernel  -> Giảm chiều không gian (Downsampling 2x2)\n");
        printf("    4. dense_kernel      -> Fully-Connected layer (Nhân ma trận vector Wx + b)\n");

        // =========================================================================
        // BƯỚC 1: PHÂN GIẢI ẢNH ĐẦU VÀO THÀNH TENSOR
        // =========================================================================
        printHeader("BƯỚC 1: PHÂN GIẢI ẢNH THÀNH TENSOR TRÊN BỘ NHỚ METAL (MTLBuffer)");
        printf("Bài toán: Nhận diện chữ số viết tay '7' kích thước 8x8 pixels.\n");
        printf("Dữ liệu ảnh gốc (grayscale) được ánh xạ thành Tensor rank-3: [Channels=1, Height=8, Width=8]\n");
        printf("Các giá trị pixel được chuẩn hóa trong khoảng [0.0..1.0] và nạp vào MTLResourceStorageModeShared.\n\n");

        const uint inChannels = 1;
        const uint inH = 8;
        const uint inW = 8;

        float imagePixels[8][8] = {
            {0.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.0},
            {0.0, 0.1, 0.1, 0.2, 0.3, 0.9, 0.8, 0.0},
            {0.0, 0.0, 0.0, 0.1, 0.7, 0.9, 0.2, 0.0},
            {0.0, 0.0, 0.0, 0.5, 0.9, 0.4, 0.0, 0.0},
            {0.0, 0.0, 0.2, 0.9, 0.6, 0.0, 0.0, 0.0},
            {0.0, 0.0, 0.6, 0.9, 0.2, 0.0, 0.0, 0.0},
            {0.0, 0.1, 0.9, 0.7, 0.0, 0.0, 0.0, 0.0},
            {0.0, 0.0, 0.9, 0.3, 0.0, 0.0, 0.0, 0.0}
        };

        id<MTLBuffer> inputBuffer = [device newBufferWithBytes:imagePixels 
                                                        length:sizeof(imagePixels) 
                                                       options:MTLResourceStorageModeShared];

        printAsciiMap((float*)imagePixels, inH, inW, "Ảnh chữ số '7'");
        printf("\n");
        printMatrix((float*)imagePixels, inH, inW, "Tensor Ảnh Đầu Vào X (1 x 8 x 8)");

        // =========================================================================
        // BƯỚC 2: CONVOLUTION LAYER & HIỂN THỊ CÁC TRỌNG SỐ TẠI LAYER
        // =========================================================================
        printHeader("BƯỚC 2: CONV2D LAYER TRÊN METAL - HIỂN THỊ TRỌNG SỐ (WEIGHTS & BIAS)");
        printf("Cấu hình Layer:\n");
        printf("  - Input Channels = %d, Output Channels (Filters) = 2, Kernel = 3x3, Stride = 1, Padding = 1\n", inChannels);
        printf("  - Filter 0: Bắt biên ngang (Horizontal Edge Detector - nét gạch ngang trên cùng)\n");
        printf("  - Filter 1: Bắt biên dọc/chéo (Vertical/Diagonal Edge Detector - nét sổ thân số 7)\n");

        const uint outChannels = 2;
        const uint kernelSize = 3;

        float convWeights[2][1][3][3] = {
            // Filter 0: Horizontal Edge Kernel
            {
                {
                    { 1.0,  2.0,  1.0},
                    { 0.0,  0.0,  0.0},
                    {-1.0, -2.0, -1.0}
                }
            },
            // Filter 1: Vertical Edge Kernel
            {
                {
                    {-1.0,  0.0,  1.0},
                    {-2.0,  0.0,  2.0},
                    {-1.0,  0.0,  1.0}
                }
            }
        };

        float convBias[2] = { 0.05f, -0.05f };

        printSubHeader("TRỌNG SỐ LAYER 1: FILTER 0 (PHÁT HIỆN BIÊN NGANG - HORIZONTAL)");
        printMatrix((float*)convWeights[0][0], 3, 3, "Kernel Weights W0 (3x3)");
        printf("  Bias b0 = %+5.2f\n", convBias[0]);

        printSubHeader("TRỌNG SỐ LAYER 1: FILTER 1 (PHÁT HIỆN BIÊN DỌC - VERTICAL)");
        printMatrix((float*)convWeights[1][0], 3, 3, "Kernel Weights W1 (3x3)");
        printf("  Bias b1 = %+5.2f\n", convBias[1]);

        size_t convOutBytes = outChannels * inH * inW * sizeof(float);
        id<MTLBuffer> weightsBuffer = [device newBufferWithBytes:convWeights length:sizeof(convWeights) options:MTLResourceStorageModeShared];
        id<MTLBuffer> biasBuffer = [device newBufferWithBytes:convBias length:sizeof(convBias) options:MTLResourceStorageModeShared];
        id<MTLBuffer> convOutBuffer = [device newBufferWithLength:convOutBytes options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cmdBuffer = [commandQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuffer computeCommandEncoder];
        [encoder setComputePipelineState:convPipeline];
        [encoder setBuffer:inputBuffer offset:0 atIndex:0];
        [encoder setBuffer:weightsBuffer offset:0 atIndex:1];
        [encoder setBuffer:biasBuffer offset:0 atIndex:2];
        [encoder setBuffer:convOutBuffer offset:0 atIndex:3];

        [encoder setBytes:&inChannels length:sizeof(uint) atIndex:4];
        [encoder setBytes:&outChannels length:sizeof(uint) atIndex:5];
        [encoder setBytes:&inH length:sizeof(uint) atIndex:6];
        [encoder setBytes:&inW length:sizeof(uint) atIndex:7];
        [encoder setBytes:&kernelSize length:sizeof(uint) atIndex:8];

        MTLSize gridSize = MTLSizeMake(inW, inH, outChannels);
        MTLSize threadgroupSize = MTLSizeMake(inW, inH, 1);
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
        [encoder endEncoding];

        uint64_t tStart = mach_absolute_time();
        [cmdBuffer commit];
        [cmdBuffer waitUntilCompleted];
        uint64_t tEnd = mach_absolute_time();

        mach_timebase_info_data_t timebase;
        mach_timebase_info(&timebase);
        double convMs = (double)(tEnd - tStart) * timebase.numer / timebase.denom / 1e6;

        printf("\n  \033[1;32m[Metal GPU Conv2D Hoàn tất trong: %.4f ms]\033[0m\n", convMs);

        float *convResult = (float *)[convOutBuffer contents];
        printSubHeader("KẾT QUẢ FEATURE MAP 0 (Phản ứng với nét ngang đầu số 7)");
        printMatrix(convResult, inH, inW, "Feature Map 0 - Conv2D (8x8)");
        printAsciiMap(convResult, inH, inW, "Bản đồ đặc trưng Biên Ngang");

        printSubHeader("KẾT QUẢ FEATURE MAP 1 (Phản ứng với nét dọc/chéo của số 7)");
        printMatrix(convResult + (inH * inW), inH, inW, "Feature Map 1 - Conv2D (8x8)");
        printAsciiMap(convResult + (inH * inW), inH, inW, "Bản đồ đặc trưng Biên Dọc");

        // =========================================================================
        // BƯỚC 3: ACTIVATION LAYER (ReLU) TRÊN GPU METAL
        // =========================================================================
        printHeader("BƯỚC 3: HÀM KÍCH HOẠT RELU (RECTIFIED LINEAR UNIT) TRÊN METAL");
        printf("Công thức Metal: f(x) = max(0.0f, x). Triệt tiêu toàn bộ giá trị âm (ức chế), giữ nguyên kích hoạt dương.\n");

        id<MTLCommandBuffer> reluCmdBuffer = [commandQueue commandBuffer];
        id<MTLComputeCommandEncoder> reluEncoder = [reluCmdBuffer computeCommandEncoder];
        [reluEncoder setComputePipelineState:reluPipeline];
        [reluEncoder setBuffer:convOutBuffer offset:0 atIndex:0];
        MTLSize reluThreads = MTLSizeMake(outChannels * inH * inW, 1, 1);
        NSUInteger maxThreads = reluPipeline.maxTotalThreadsPerThreadgroup;
        MTLSize reluGroup = MTLSizeMake(maxThreads > 64 ? 64 : maxThreads, 1, 1);
        [reluEncoder dispatchThreads:reluThreads threadsPerThreadgroup:reluGroup];
        [reluEncoder endEncoding];
        [reluCmdBuffer commit];
        [reluCmdBuffer waitUntilCompleted];

        printSubHeader("FEATURE MAP 0 SAU KHI QUA RELU (Chỉ còn năng lượng kích hoạt dương)");
        printMatrix(convResult, inH, inW, "Feature Map 0 (ReLU)");
        printSubHeader("FEATURE MAP 1 SAU KHI QUA RELU");
        printMatrix(convResult + (inH * inW), inH, inW, "Feature Map 1 (ReLU)");

        // =========================================================================
        // BƯỚC 4: POOLING LAYER (MAX POOLING 2x2) TRÊN GPU METAL
        // =========================================================================
        printHeader("BƯỚC 4: MAX POOLING (2x2, STRIDE 2) - GIẢM CHIỀU KHÔNG GIAN TRÊN METAL");
        printf("Chuyển đổi kích thước Tensor: [%d, %d, %d] -> [%d, %d, %d]\n", 
               outChannels, inH, inW, outChannels, inH / 2, inW / 2);
        printf("Lấy cực đại cục bộ trong từng khối 2x2, giúp giảm số tham số và chống biến dạng hình học.\n");

        const uint poolH = inH / 2;
        const uint poolW = inW / 2;
        size_t poolOutBytes = outChannels * poolH * poolW * sizeof(float);
        id<MTLBuffer> poolOutBuffer = [device newBufferWithLength:poolOutBytes options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> poolCmdBuffer = [commandQueue commandBuffer];
        id<MTLComputeCommandEncoder> poolEncoder = [poolCmdBuffer computeCommandEncoder];
        [poolEncoder setComputePipelineState:poolPipeline];
        [poolEncoder setBuffer:convOutBuffer offset:0 atIndex:0];
        [poolEncoder setBuffer:poolOutBuffer offset:0 atIndex:1];
        [poolEncoder setBytes:&outChannels length:sizeof(uint) atIndex:2];
        [poolEncoder setBytes:&inH length:sizeof(uint) atIndex:3];
        [poolEncoder setBytes:&inW length:sizeof(uint) atIndex:4];

        MTLSize poolGrid = MTLSizeMake(poolW, poolH, outChannels);
        MTLSize poolGroup = MTLSizeMake(poolW, poolH, 1);
        [poolEncoder dispatchThreads:poolGrid threadsPerThreadgroup:poolGroup];
        [poolEncoder endEncoding];
        [poolCmdBuffer commit];
        [poolCmdBuffer waitUntilCompleted];

        float *poolResult = (float *)[poolOutBuffer contents];
        printSubHeader("FEATURE MAP 0 SAU MAX POOLING (4x4)");
        printMatrix(poolResult, poolH, poolW, "Pooled Map 0");
        printAsciiMap(poolResult, poolH, poolW, "Pooled Map 0 Pattern");

        printSubHeader("FEATURE MAP 1 SAU MAX POOLING (4x4)");
        printMatrix(poolResult + (poolH * poolW), poolH, poolW, "Pooled Map 1");
        printAsciiMap(poolResult + (poolH * poolW), poolH, poolW, "Pooled Map 1 Pattern");

        // =========================================================================
        // BƯỚC 5: FLATTEN VÀ FULLY CONNECTED LAYER (DENSE LAYER)
        // =========================================================================
        printHeader("BƯỚC 5: FLATTEN -> FULLY CONNECTED (DENSE) LAYER TRÊN GPU METAL");
        uint inFeatures = outChannels * poolH * poolW; // 2 * 4 * 4 = 32
        uint numClasses = 3; // 3 lớp: [0: Số '0', 1: Số '1', 2: Số '7']

        printf("1. Flatten Tensor: [%d x %d x %d] -> Trải phẳng thành 1D Feature Vector có %d chiều\n\n",
               outChannels, poolH, poolW, inFeatures);

        printf("  Vector đặc trưng x = [x0 .. x%d]:\n  [ ", inFeatures - 1);
        for (uint i = 0; i < inFeatures; i++) {
            printf("%.2f%s", poolResult[i], (i < inFeatures - 1) ? ", " : " ]\n\n");
        }

        printSubHeader("HIỂN THỊ TOÀN BỘ MA TRẬN TRỌNG SỐ W VÀ VECTOR BIAS b CỦA FC LAYER");
        printf("Công thức: z = W · x + b. Kích thước W: [%d x %d], Bias b: [%d x 1]\n", numClasses, inFeatures, numClasses);

        float fcWeights[3][32];
        memset(fcWeights, 0, sizeof(fcWeights));

        // Lớp 0 (Số 0): Thích hình vòng khép kín, triệt tiêu nét chéo/ngang đơn
        for (int i = 0; i < 32; i++) fcWeights[0][i] = -0.15f + ((float)(i % 5)) * 0.05f;
        // Lớp 1 (Số 1): Chỉ nhạy với trục dọc giữa
        for (int i = 0; i < 32; i++) fcWeights[1][i] = (i >= 16 && (i % 4 == 1 || i % 4 == 2)) ? 0.35f : -0.20f;
        // Lớp 2 (Số 7): Tương quan cực cao với nét ngang đỉnh (Map 0) và nét chéo/dọc (Map 1)
        for (int i = 0; i < 16; i++) fcWeights[2][i] = (i < 8) ? 0.48f : 0.08f; // Hàng trên cùng của map ngang
        for (int i = 16; i < 32; i++) fcWeights[2][i] = 0.40f;                  // Nét sổ thân của map dọc

        float fcBias[3] = { -0.50f, -0.20f, 0.30f };
        const char *classNames[3] = { "Lớp 0: Chữ số '0'", "Lớp 1: Chữ số '1'", "Lớp 2: Chữ số '7'" };

        for (int c = 0; c < numClasses; c++) {
            printf("\n\033[1;34mTrọng số W cho %s (32 liên kết synap):\033[0m\n", classNames[c]);
            for (int r = 0; r < 4; r++) {
                printf("    [");
                for (int col = 0; col < 8; col++) {
                    printf("%+5.2f ", fcWeights[c][r * 8 + col]);
                }
                printf("]\n");
            }
            printf("    Bias b[%d] = %+5.2f\n", c, fcBias[c]);
        }

        id<MTLBuffer> fcWeightsBuffer = [device newBufferWithBytes:fcWeights length:sizeof(fcWeights) options:MTLResourceStorageModeShared];
        id<MTLBuffer> fcBiasBuffer = [device newBufferWithBytes:fcBias length:sizeof(fcBias) options:MTLResourceStorageModeShared];
        id<MTLBuffer> fcOutBuffer = [device newBufferWithLength:numClasses * sizeof(float) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> denseCmdBuffer = [commandQueue commandBuffer];
        id<MTLComputeCommandEncoder> denseEncoder = [denseCmdBuffer computeCommandEncoder];
        [denseEncoder setComputePipelineState:densePipeline];
        [denseEncoder setBuffer:poolOutBuffer offset:0 atIndex:0];
        [denseEncoder setBuffer:fcWeightsBuffer offset:0 atIndex:1];
        [denseEncoder setBuffer:fcBiasBuffer offset:0 atIndex:2];
        [denseEncoder setBuffer:fcOutBuffer offset:0 atIndex:3];
        [denseEncoder setBytes:&inFeatures length:sizeof(uint) atIndex:4];

        MTLSize denseThreads = MTLSizeMake(numClasses, 1, 1);
        MTLSize denseGroup = MTLSizeMake(numClasses, 1, 1);
        [denseEncoder dispatchThreads:denseThreads threadsPerThreadgroup:denseGroup];
        [denseEncoder endEncoding];
        [denseCmdBuffer commit];
        [denseCmdBuffer waitUntilCompleted];

        float *logits = (float *)[fcOutBuffer contents];

        // Softmax: p_i = exp(z_i) / sum(exp(z_j))
        float expSum = 0.0f;
        float probs[3];
        for (int c = 0; c < numClasses; c++) {
            probs[c] = expf(logits[c]);
            expSum += probs[c];
        }
        for (int c = 0; c < numClasses; c++) {
            probs[c] /= expSum;
        }

        printHeader("KẾT QUẢ DỰ ĐOÁN CUỐI CÙNG (LOGITS & PHÂN PHỐI XÁC SUẤT SOFTMAX)");
        printf("\n\033[1;37m%-20s | %-12s | %-15s | %s\033[0m\n", "Phân lớp (Class)", "Logit z", "Xác suất (%)", "Biểu đồ xác suất");
        printf("------------------------------------------------------------------------------------\n");
        for (int c = 0; c < numClasses; c++) {
            int barLen = (int)(probs[c] * 35.0f);
            char bar[36];
            for (int b = 0; b < barLen; b++) bar[b] = '=';
            bar[barLen] = '\0';
            
            if (probs[c] > 0.5f) {
                printf("\033[1;32m%-20s | %+10.3f   | %12.2f%%    | [ %-35s ] >>> DỰ ĐOÁN\033[0m\n", 
                       classNames[c], logits[c], probs[c] * 100.0f, bar);
            } else {
                printf("%-20s | %+10.3f   | %12.2f%%    | [ %-35s ]\n", 
                       classNames[c], logits[c], probs[c] * 100.0f, bar);
            }
        }

        printHeader("TỔNG KẾT LUỒNG DỮ LIỆU CNN ĐÃ THỰC THI TRÊN METAL GPU");
        printf("1. Input Image:      [1 x 8 x 8]       -> Metal Shared Buffer (64 floats)\n");
        printf("2. Conv2D Layer:     [2 x 1 x 3 x 3]   -> 2 Kernels (Horizontal + Vertical edges) -> Output: [2 x 8 x 8]\n");
        printf("3. ReLU Layer:       f(x) = max(0, x)  -> Triệt tiêu phản ứng âm trên GPU\n");
        printf("4. MaxPool2D Layer:  Window 2x2, s=2   -> Downsampling không gian còn [2 x 4 x 4]\n");
        printf("5. Flatten Vector:   [2 x 4 x 4]       -> Duỗi thành 32D Feature Vector\n");
        printf("6. FC Layer:         Weights [3 x 32]  -> Tính z = Wx + b -> Phân phối Softmax\n");
        printf("======================================================================\n\n");
    }
    return 0;
}
