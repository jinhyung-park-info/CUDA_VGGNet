#include "vgg16_cuda.h"

__global__ void serial_relu(float* feature_map, int size);
__global__ void serial_pool(float* input, float* output, int B, int C, int H, int W);
__global__ void serial_fc(float* input, float* output, float* weight, float* bias, int B, int IC, int OC);
__global__ void serial_normalize(const uint8_t* const image, float* input, int input_size, int batch, int num_input_channels);
__global__ void serial_pad(float* input, float* input_padded, int B, int C, int H, int W, int P);
__global__ void serial_conv(float* input, float* output, float* weight, float* bias, int B, int H, int W, int IC, int OC, int K);

__global__ void gpu_normalize(const uint8_t* const image, float* input, int input_size, int input_channel) {
  // Initialize variables
  float max_int = 255.0L;
  float mean = 0.5L;
  float var = 0.5L;
  int batch = blockIdx.z;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  // Normalize
  for (int i = 0; i < input_channel; i++) {
    int idx = (batch * input_channel + i) * input_size * input_size + row * input_size + col;
    input[idx] = image[idx] / max_int;
    __syncthreads();
    input[idx] = (image[idx] - mean) / var;
    __syncthreads();
  }

  if (batch == 100) {
    if (row == 0 && col == 0) {
    printf("=== Normalizing ===\n");
  }
  }

  __syncthreads();

  if (batch == 100 && row == 0 && col == 0) {
      for (int i = 0; i < 128; i++) {
        printf("Batch %d s first pixel value : %f\n", i, input[i * input_size * input_size * input_channel]);
      }
  }

}


__global__ void gpu_pad(float* input, float* input_padded, int B, int C, int H, int W, int P) {

    int batch = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int H_OUT = H+2*P;
    int W_OUT = W+2*P;

    for (int i = 0; i < C; i++) {
        // Init values
        int input_base = (batch * C + i) * (H * W) + row * (W) + col;
        // Set output with max value
        int output_index = (batch * C + i) * (H_OUT * W_OUT) + (row + P) * W_OUT + (col + P);
        input_padded[output_index] = input[input_base];
        __syncthreads();
    }

    __syncthreads();

    if (batch == 100 && row == 0 && col == 0) {
       printf("=== Padding Done ===\n");
    }
}


__global__ void gpu_conv(float* input, float* output, float* weight,
                      float* bias, int B, int H, int W, int IC, int OC,
                      int K) {

    int b = blockIdx.z;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int local_sum = 0;

    // Initialize variable
    int H_OUT = H - (K - 1);
    int W_OUT = W - (K - 1);

    // Convolution
    for (int oc = 0; oc < OC; oc++) {      // Output Channel
        int output_index = b * (OC * H_OUT * W_OUT) + oc * (H_OUT * W_OUT) + h * W_OUT + w;
      local_sum = bias[oc];

        for (int ic = 0; ic < IC; ic++) {
            int input_base = b * (IC * H * W) + ic * (H * W) + h * (W) + w;
            int kernel_base = oc * (IC * K * K) + ic * (K * K);

            for (int kh = 0; kh < K; kh++) {
                for (int kw = 0; kw < K; kw++) {
                    float val = input[input_base + kh * (W) + kw] * weight[kernel_base + kh * (K) + kw];
                    local_sum += val;
                }
            }
        }
      output[output_index] = local_sum;
        __syncthreads();
    }

    __syncthreads();
    if (b == 100 && h == 0 && w == 0) {
        printf("====Convolution====\n");
    }

}

__global__ void gpu_relu(float* feature_map, int size, int num_channels) {
    // relu
    int batch = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    for (int c = 0; c < num_channels; c++) {
        int idx = batch * (num_channels * size * size) + c * (size * size) + row * size + col;

        if (feature_map[idx] < 0.0) {
            feature_map[idx] = 0.0;
        }
        __syncthreads();
    }

    __syncthreads();

    if (batch == 100 && row ==0 && col ==0) {
        printf("====Relu====\n");
    }
}

__global__ void gpu_pool(float* input, float* output, int B, int C, int H, int W) {

    int scale = 2;

    int b = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y * scale;
    int col = blockIdx.x * blockDim.x + threadIdx.x * scale;
    
    int H_OUT = H / scale;
    int W_OUT = W / scale;

    // Max Pooling
    for (int c = 0; c < C; c++) {

        // Init values
        int input_base = b * (C * H * W) + c * (H * W) + row * (W) + col;
        int max_sh = 0;
        int max_sw = 0;
        float max_val = -3.40282e+38;
        // Find maximum
        for (int sh = 0; sh < scale; sh++) {
            for (int sw = 0; sw < scale; sw++) {
                float val = input[input_base + sh * (W) + sw];
                if (val - max_val > 1.19209e-007) {
                    max_val = val;
                    max_sh = sh;
                    max_sw = sw;
                }
            }
        }

        // Set output with max value
        // TODO Check

        int output_index = b * (C * H_OUT * W_OUT) + c * (H_OUT * W_OUT) + (row / 2) * W_OUT + (col / 2);
        output[output_index] = max_val;
        __syncthreads();
    }

    __syncthreads();

    if (b == 100 && row == 0 && col == 0) {
        printf("==== Pooling ====\n");
    }
}

__global__ void gpu_fc(float* input, float* output, float* weight, float* bias, int B, int IC, int OC) {
    // Fully Connected
    int batch = blockIdx.z;
    int col = threadIdx.x;
    
    int idx = batch * OC + col;
    int local_sum = bias[col];
    __syncthreads();

    for (int ic = 0; ic < IC; ic++) {
        local_sum += weight[col * IC + ic] * input[batch * IC + ic];
    }
    output[idx] = local_sum;
    __syncthreads();

    if (batch == 100 && col == 0) {
        printf("==== FC ====\n");
    }
}

void vgg16_cuda::predict(int batch) {

    dim3 dimGrid1_1(1, 1, batch); // (1, 1, 3 * 128)
    dim3 dimBlock1_1(input_size, input_size, 1);  // (32, 32, 1)
    serial_normalize<<<1, 1>>>(d_image, d_input, input_size, batch, input_channel);
    //gpu_normalize<<<dimGrid1_1, dimBlock1_1>>>(d_image, d_input, input_size, input_channel);   
    gpu_pad<<<dimGrid1_1, dimBlock1_1>>>(d_input, d_input_padded, batch, input_channel, input_size, input_size, conv1_1_padding_size);

    dim3 dimGrid1_2(1, 1, batch);
    dim3 dimBlock1_2(C1_1_size, C1_1_size, 1);
    gpu_conv<<<dimGrid1_2, dimBlock1_2>>>(d_input_padded, d_C1_1_feature_map, d_conv1_1_weight, d_conv1_1_bias, batch, input_size+2*conv1_1_padding_size,
                                          input_size+2*conv1_1_padding_size, conv1_1_in_channel, conv1_1_out_channel, conv1_1_kernel_size);
    gpu_relu<<<dimGrid1_2, dimBlock1_2>>>(d_C1_1_feature_map, C1_1_size, conv1_1_out_channel);
    gpu_pad<<<dimGrid1_2, dimBlock1_2>>>(d_C1_1_feature_map, d_C1_1_feature_map_padded, batch, C1_1_channel, C1_1_size, C1_1_size, conv1_2_padding_size);

    dim3 dimGrid1_3(1, 1, batch);
    dim3 dimBlock1_3(C1_2_size, C1_2_size, 1);
    gpu_conv<<<dimGrid1_3, dimBlock1_3>>>(d_C1_1_feature_map_padded, d_C1_2_feature_map, d_conv1_2_weight, d_conv1_2_bias, batch, C1_1_size+2*conv1_2_padding_size,
                                          C1_1_size+2*conv1_2_padding_size, conv1_2_in_channel, conv1_2_out_channel, conv1_2_kernel_size);
    gpu_relu<<<dimGrid1_3, dimBlock1_3>>>(d_C1_2_feature_map, C1_2_size, conv1_2_out_channel);
    
    dim3 dimGrid1_4(1, 1, batch);
    dim3 dimBlock1_4(S1_size, S1_size, 1);
    gpu_pool<<<dimGrid1_4, dimBlock1_4>>>(d_C1_2_feature_map, d_S1_feature_map, batch, C1_2_channel, C1_2_size, C1_2_size);

    //////////BLOCK 2/////////////////////////////////
    gpu_pad<<<dimGrid1_4, dimBlock1_4>>>(d_S1_feature_map, d_S1_feature_map_padded, batch, S1_channel, S1_size, S1_size, conv2_1_padding_size);
    
    dim3 dimGrid2_1(1, 1, batch);
    dim3 dimBlock2_1(C2_1_size, C2_1_size, 1);
    gpu_conv<<<dimGrid2_1, dimBlock2_1>>>(d_S1_feature_map_padded, d_C2_1_feature_map, d_conv2_1_weight, d_conv2_1_bias, batch, S1_size+2*conv2_1_padding_size,
                                          S1_size+2*conv2_1_padding_size, conv2_1_in_channel, conv2_1_out_channel, conv2_1_kernel_size);
    gpu_relu<<<dimGrid2_1, dimBlock2_1>>>(d_C2_1_feature_map, C2_1_size, conv2_1_out_channel);
    gpu_pad<<<dimGrid2_1, dimBlock2_1>>>(d_C2_1_feature_map, d_C2_1_feature_map_padded, batch, C2_1_channel, C2_1_size, C2_1_size, conv2_2_padding_size);

    dim3 dimGrid2_2(1, 1, batch);
    dim3 dimBlock2_2(C2_2_size, C2_2_size, 1);
    gpu_conv<<<dimGrid2_2, dimBlock2_2>>>(d_C2_1_feature_map_padded, d_C2_2_feature_map, d_conv2_2_weight, d_conv2_2_bias, batch, C2_1_size+2*conv2_2_padding_size,
                                          C2_1_size+2*conv2_2_padding_size, conv2_2_in_channel, conv2_2_out_channel, conv2_2_kernel_size);
    gpu_relu<<<dimGrid2_2, dimBlock2_2>>>(d_C2_2_feature_map, C2_2_size, conv2_2_out_channel);

    dim3 dimGrid2_3(1, 1, batch);
    dim3 dimBlock2_3(S2_size, S2_size, 1);
    gpu_pool<<<dimGrid2_3, dimBlock2_3>>>(d_C2_2_feature_map, d_S2_feature_map, batch, C2_2_channel, C2_2_size, C2_2_size);

    //////////BLOCK 3/////////////////////////////////
    gpu_pad<<<dimGrid2_3, dimBlock2_3>>>(d_S2_feature_map, d_S2_feature_map_padded, batch, S2_channel, S2_size, S2_size, conv3_1_padding_size);

    dim3 dimGrid3_1(1, 1, batch);
    dim3 dimBlock3_1(C3_1_size, C3_1_size, 1);
    gpu_conv<<<dimGrid3_1, dimBlock3_1>>>(d_S2_feature_map_padded, d_C3_1_feature_map, d_conv3_1_weight, d_conv3_1_bias, batch, S2_size+2*conv3_1_padding_size,
                                          S2_size+2*conv3_1_padding_size, conv3_1_in_channel, conv3_1_out_channel, conv3_1_kernel_size);
    gpu_relu<<<dimGrid3_1, dimBlock3_1>>>(d_C3_1_feature_map, C3_1_size, conv3_1_out_channel);
    gpu_pad<<<dimGrid3_1, dimBlock3_1>>>(d_C3_1_feature_map, d_C3_1_feature_map_padded, batch, C3_1_channel, C3_1_size, C3_1_size, conv3_2_padding_size);

    dim3 dimGrid3_2(1, 1, batch);
    dim3 dimBlock3_2(C3_2_size, C3_2_size, 1);
    gpu_conv<<<dimGrid3_2, dimBlock3_2>>>(d_C3_1_feature_map_padded, d_C3_2_feature_map, d_conv3_2_weight, d_conv3_2_bias, batch, C3_1_size+2*conv3_2_padding_size,
                                          C3_1_size+2*conv3_2_padding_size, conv3_2_in_channel, conv3_2_out_channel, conv3_2_kernel_size);
    gpu_relu<<<dimGrid3_2, dimBlock3_2>>>(d_C3_2_feature_map, C3_2_size, conv3_2_out_channel);
    gpu_pad<<<dimGrid3_2, dimBlock3_2>>>(d_C3_2_feature_map, d_C3_2_feature_map_padded, batch, C3_2_channel, C3_2_size, C3_2_size, conv3_3_padding_size);

    dim3 dimGrid3_3(1, 1, batch);
    dim3 dimBlock3_3(C3_3_size, C3_3_size, 1);
    gpu_conv<<<dimGrid3_3, dimBlock3_3>>>(d_C3_2_feature_map_padded, d_C3_3_feature_map, d_conv3_3_weight, d_conv3_3_bias, batch, C3_2_size+2*conv3_3_padding_size,
                       C3_2_size+2*conv3_3_padding_size, conv3_3_in_channel, conv3_3_out_channel, conv3_3_kernel_size);
    gpu_relu<<<dimGrid3_3, dimBlock3_3>>>(d_C3_3_feature_map, C3_3_size, conv3_3_out_channel);

    dim3 dimGrid3_4(1, 1, batch);
    dim3 dimBlock3_4(S3_size, S3_size, 1);
    gpu_pool<<<dimGrid3_4, dimBlock3_4>>>(d_C3_3_feature_map, d_S3_feature_map, batch, C3_3_channel, C3_3_size, C3_3_size);

    //////////BLOCK 4/////////////////////////////////
    gpu_pad<<<dimGrid3_4, dimBlock3_4>>>(d_S3_feature_map, d_S3_feature_map_padded, batch, S3_channel, S3_size, S3_size, conv4_1_padding_size);

    dim3 dimGrid4_1(1, 1, batch);
    dim3 dimBlock4_1(C4_1_size, C4_1_size, 1);    
    gpu_conv<<<dimGrid4_1, dimBlock4_1>>>(d_S3_feature_map_padded, d_C4_1_feature_map, d_conv4_1_weight, d_conv4_1_bias, batch, S3_size+2*conv4_1_padding_size,
                                          S3_size+2*conv4_1_padding_size, conv4_1_in_channel, conv4_1_out_channel, conv4_1_kernel_size);
    gpu_relu<<<dimGrid4_1, dimBlock4_1>>>(d_C4_1_feature_map, C4_1_size, conv4_1_out_channel);
    gpu_pad<<<dimGrid4_1, dimBlock4_1>>>(d_C4_1_feature_map, d_C4_1_feature_map_padded, batch, C4_1_channel, C4_1_size, C4_1_size, conv4_2_padding_size);

    dim3 dimGrid4_2(1, 1, batch);
    dim3 dimBlock4_2(C4_2_size, C4_2_size, 1);    
    gpu_conv<<<dimGrid4_2, dimBlock4_2>>>(d_C4_1_feature_map_padded, d_C4_2_feature_map, d_conv4_2_weight, d_conv4_2_bias, batch, C4_1_size+2*conv4_2_padding_size,
                                          C4_1_size+2*conv4_2_padding_size, conv4_2_in_channel, conv4_2_out_channel, conv4_2_kernel_size);
    gpu_relu<<<dimGrid4_2, dimBlock4_2>>>(d_C4_2_feature_map, C4_2_size, conv4_2_out_channel);
    gpu_pad<<<dimGrid4_2, dimBlock4_2>>>(d_C4_2_feature_map, d_C4_2_feature_map_padded, batch, C4_2_channel, C4_2_size, C4_2_size, conv4_3_padding_size);

    dim3 dimGrid4_3(1, 1, batch);
    dim3 dimBlock4_3(C4_3_size, C4_3_size, 1);    
    gpu_conv<<<dimGrid4_3, dimBlock4_3>>>(d_C4_2_feature_map_padded, d_C4_3_feature_map, d_conv4_3_weight, d_conv4_3_bias, batch, C4_2_size+2*conv4_3_padding_size,
                                          C4_2_size+2*conv4_3_padding_size, conv4_3_in_channel, conv4_3_out_channel, conv4_3_kernel_size);
    gpu_relu<<<dimGrid4_3, dimBlock4_3>>>(d_C4_3_feature_map, C4_3_size, conv4_3_out_channel);

    dim3 dimGrid4_4(1, 1, batch);
    dim3 dimBlock4_4(S4_size, S4_size, 1);    
    gpu_pool<<<dimGrid4_4, dimBlock4_4>>>(d_C4_3_feature_map, d_S4_feature_map, batch, C4_3_channel, C4_3_size, C4_3_size);

    //////////BLOCK 5/////////////////////////////////
    gpu_pad<<<dimGrid4_4, dimBlock4_4>>>(d_S4_feature_map, d_S4_feature_map_padded, batch, S4_channel, S4_size, S4_size, conv5_1_padding_size);

    dim3 dimGrid5_1(1, 1, batch);
    dim3 dimBlock5_1(C5_1_size, C5_1_size, 1);
    gpu_conv<<<dimGrid5_1, dimBlock5_1>>>(d_S4_feature_map_padded, d_C5_1_feature_map, d_conv5_1_weight, d_conv5_1_bias, batch, S4_size+2*conv5_1_padding_size,
                                          S4_size+2*conv5_1_padding_size, conv5_1_in_channel, conv5_1_out_channel, conv5_1_kernel_size);
    gpu_relu<<<dimGrid5_1, dimBlock5_1>>>(d_C5_1_feature_map, C5_1_size, conv5_1_out_channel);
    gpu_pad<<<dimGrid5_1, dimBlock5_1>>>(d_C5_1_feature_map, d_C5_1_feature_map_padded, batch, C5_1_channel, C5_1_size, C5_1_size, conv5_2_padding_size);

    dim3 dimGrid5_2(1, 1, batch);
    dim3 dimBlock5_2(C5_2_size, C5_2_size, 1);
    gpu_conv<<<dimGrid5_2, dimBlock5_2>>>(d_C5_1_feature_map_padded, d_C5_2_feature_map, d_conv5_2_weight, d_conv5_2_bias, batch, C5_1_size+2*conv5_2_padding_size,
                                          C5_1_size+2*conv5_2_padding_size, conv5_2_in_channel, conv5_2_out_channel, conv5_2_kernel_size);
    gpu_relu<<<dimGrid5_2, dimBlock5_2>>>(d_C5_2_feature_map, C5_2_size, conv5_2_out_channel);
    gpu_pad<<<dimGrid5_2, dimBlock5_2>>>(d_C5_2_feature_map, d_C5_2_feature_map_padded, batch, C5_2_channel, C5_2_size, C5_2_size, conv5_3_padding_size);

    dim3 dimGrid5_3(1, 1, batch);
    dim3 dimBlock5_3(C5_3_size, C5_3_size, 1);
    gpu_conv<<<dimGrid5_3, dimBlock5_3>>>(d_C5_2_feature_map_padded, d_C5_3_feature_map, d_conv5_3_weight, d_conv5_3_bias, batch, C5_2_size+2*conv5_3_padding_size,
                                          C5_2_size+2*conv5_3_padding_size, conv5_3_in_channel, conv5_3_out_channel, conv5_3_kernel_size);
    gpu_relu<<<dimGrid5_3, dimBlock5_3>>>(d_C5_3_feature_map, C5_3_size, conv5_3_out_channel);

    dim3 dimGrid5_4(1, 1, batch);
    dim3 dimBlock5_4(S5_size, S5_size, 1);
    gpu_pool<<<dimGrid5_4, dimBlock5_4>>>(d_C5_3_feature_map, d_S5_feature_map, batch, C5_3_channel, C5_3_size, C5_3_size);

    dim3 dimGrid5_5(1, 1, batch);
    dim3 dimBlock5_5(fc1_out_channel, 1, 1);
    gpu_fc<<<dimGrid5_5, dimBlock5_5>>>(d_S5_feature_map, d_output, d_fc1_weight, d_fc1_bias, batch, fc1_in_channel, fc1_out_channel);

}

void vgg16_cuda::prepare_device_memory(uint8_t* image) {
  // Alloc Model Parameters

  //////////BLOCK 1/////////////////////////////////
  cudaMalloc((void**)&d_conv1_1_weight,
             sizeof(float) * conv1_1_in_channel * conv1_1_out_channel *
                 conv1_1_kernel_size * conv1_1_kernel_size);
  cudaMalloc((void**)&d_conv1_1_bias, sizeof(float) * conv1_1_out_channel);
  cudaMalloc((void**)&d_conv1_2_weight,
             sizeof(float) * conv1_2_in_channel * conv1_2_out_channel *
                 conv1_2_kernel_size * conv1_2_kernel_size);
  cudaMalloc((void**)&d_conv1_2_bias, sizeof(float) * conv1_2_out_channel);

  //////////BLOCK 2/////////////////////////////////
  cudaMalloc((void**)&d_conv2_1_weight,
             sizeof(float) * conv2_1_in_channel * conv2_1_out_channel *
                 conv2_1_kernel_size * conv2_1_kernel_size);
  cudaMalloc((void**)&d_conv2_1_bias, sizeof(float) * conv2_1_out_channel);
  cudaMalloc((void**)&d_conv2_2_weight,
             sizeof(float) * conv2_2_in_channel * conv2_2_out_channel *
                 conv2_2_kernel_size * conv2_2_kernel_size);
  cudaMalloc((void**)&d_conv2_2_bias, sizeof(float) * conv2_2_out_channel);

  //////////BLOCK 3/////////////////////////////////
  cudaMalloc((void**)&d_conv3_1_weight,
             sizeof(float) * conv3_1_in_channel * conv3_1_out_channel *
                 conv3_1_kernel_size * conv3_1_kernel_size);
  cudaMalloc((void**)&d_conv3_1_bias, sizeof(float) * conv3_1_out_channel);
  cudaMalloc((void**)&d_conv3_2_weight,
             sizeof(float) * conv3_2_in_channel * conv3_2_out_channel *
                 conv3_2_kernel_size * conv3_2_kernel_size);
  cudaMalloc((void**)&d_conv3_2_bias, sizeof(float) * conv3_2_out_channel);
  cudaMalloc((void**)&d_conv3_3_weight,
             sizeof(float) * conv3_3_in_channel * conv3_3_out_channel *
                 conv3_3_kernel_size * conv3_3_kernel_size);
  cudaMalloc((void**)&d_conv3_3_bias, sizeof(float) * conv3_3_out_channel);

  //////////BLOCK 4/////////////////////////////////
  cudaMalloc((void**)&d_conv4_1_weight,
             sizeof(float) * conv4_1_in_channel * conv4_1_out_channel *
                 conv4_1_kernel_size * conv4_1_kernel_size);
  cudaMalloc((void**)&d_conv4_1_bias, sizeof(float) * conv4_1_out_channel);
  cudaMalloc((void**)&d_conv4_2_weight,
             sizeof(float) * conv4_2_in_channel * conv4_2_out_channel *
                 conv4_2_kernel_size * conv4_2_kernel_size);
  cudaMalloc((void**)&d_conv4_2_bias, sizeof(float) * conv4_2_out_channel);
  cudaMalloc((void**)&d_conv4_3_weight,
             sizeof(float) * conv4_3_in_channel * conv4_3_out_channel *
                 conv4_3_kernel_size * conv4_3_kernel_size);
  cudaMalloc((void**)&d_conv4_3_bias, sizeof(float) * conv4_3_out_channel);

  //////////BLOCK 5/////////////////////////////////
  cudaMalloc((void**)&d_conv5_1_weight,
             sizeof(float) * conv5_1_in_channel * conv5_1_out_channel *
                 conv5_1_kernel_size * conv5_1_kernel_size);
  cudaMalloc((void**)&d_conv5_1_bias, sizeof(float) * conv5_1_out_channel);
  cudaMalloc((void**)&d_conv5_2_weight,
             sizeof(float) * conv5_2_in_channel * conv5_2_out_channel *
                 conv5_2_kernel_size * conv5_2_kernel_size);
  cudaMalloc((void**)&d_conv5_2_bias, sizeof(float) * conv5_2_out_channel);
  cudaMalloc((void**)&d_conv5_3_weight,
             sizeof(float) * conv5_3_in_channel * conv5_3_out_channel *
                 conv5_3_kernel_size * conv5_3_kernel_size);
  cudaMalloc((void**)&d_conv5_3_bias, sizeof(float) * conv5_3_out_channel);

  //////////FC 1////////////////////////////////////
  cudaMalloc((void**)&d_fc1_weight,
             sizeof(float) * fc1_in_channel * fc1_out_channel);
  cudaMalloc((void**)&d_fc1_bias, sizeof(float) * fc1_out_channel);

  // Alloc Activations
  cudaMalloc((void**)&d_image,
             sizeof(uint8_t) * batch * input_size * input_size * input_channel);
  cudaMalloc((void**)&d_input,
             sizeof(float) * batch * input_channel * input_size * input_size);

  //////////BLOCK 1/////////////////////////////////
  cudaMalloc((void**)&d_input_padded,
             sizeof(float) * batch * input_channel * (input_size+2*conv1_1_padding_size) * (input_size+2*conv1_1_padding_size));
  cudaMalloc((void**)&d_C1_1_feature_map,
             sizeof(float) * batch * C1_1_channel * C1_1_size * C1_1_size);
  cudaMalloc((void**)&d_C1_1_feature_map_padded,
             sizeof(float) * batch * C1_1_channel * (C1_1_size+2*conv1_2_padding_size) * (C1_1_size+2*conv1_2_padding_size));
  cudaMalloc((void**)&d_C1_2_feature_map,
             sizeof(float) * batch * C1_2_channel * C1_2_size * C1_2_size);
  cudaMalloc((void**)&d_S1_feature_map,
             sizeof(float) * batch * S1_channel * S1_size * S1_size);

  //////////BLOCK 2/////////////////////////////////
  cudaMalloc((void**)&d_S1_feature_map_padded,
             sizeof(float) * batch * S1_channel * (S1_size+2*conv2_1_padding_size) * (S1_size+2*conv2_1_padding_size));
  cudaMalloc((void**)&d_C2_1_feature_map,
             sizeof(float) * batch * C2_1_channel * C2_1_size * C2_1_size);
  cudaMalloc((void**)&d_C2_1_feature_map_padded,
             sizeof(float) * batch * C2_1_channel * (C2_1_size+2*conv2_2_padding_size) * (C2_1_size+2*conv2_2_padding_size));
  cudaMalloc((void**)&d_C2_2_feature_map,
             sizeof(float) * batch * C2_2_channel * C2_2_size * C2_2_size);
  cudaMalloc((void**)&d_S2_feature_map,
             sizeof(float) * batch * S2_channel * S2_size * S2_size);

  //////////BLOCK 3/////////////////////////////////
  cudaMalloc((void**)&d_S2_feature_map_padded,
             sizeof(float) * batch * S2_channel * (S2_size+2*conv3_1_padding_size) * (S2_size+2*conv3_1_padding_size));
  cudaMalloc((void**)&d_C3_1_feature_map,
             sizeof(float) * batch * C3_1_channel * C3_1_size * C3_1_size);
  cudaMalloc((void**)&d_C3_1_feature_map_padded,
             sizeof(float) * batch * C3_1_channel * (C3_1_size+2*conv3_2_padding_size) * (C3_1_size+2*conv3_2_padding_size));
  cudaMalloc((void**)&d_C3_2_feature_map,
             sizeof(float) * batch * C3_2_channel * C3_2_size * C3_2_size);
  cudaMalloc((void**)&d_C3_2_feature_map_padded,
             sizeof(float) * batch * C3_2_channel * (C3_2_size+2*conv3_3_padding_size) * (C3_2_size+2*conv3_3_padding_size));
  cudaMalloc((void**)&d_C3_3_feature_map,
             sizeof(float) * batch * C3_3_channel * C3_3_size * C3_3_size);
  cudaMalloc((void**)&d_S3_feature_map,
             sizeof(float) * batch * S3_channel * S3_size * S3_size);

  //////////BLOCK 4/////////////////////////////////
  cudaMalloc((void**)&d_S3_feature_map_padded,
             sizeof(float) * batch * S3_channel * (S3_size+2*conv4_1_padding_size) * (S3_size+2*conv4_1_padding_size));
  cudaMalloc((void**)&d_C4_1_feature_map,
             sizeof(float) * batch * C4_1_channel * C4_1_size * C4_1_size);
  cudaMalloc((void**)&d_C4_1_feature_map_padded,
             sizeof(float) * batch * C4_1_channel * (C4_1_size+2*conv4_2_padding_size) * (C4_1_size+2*conv4_2_padding_size));
  cudaMalloc((void**)&d_C4_2_feature_map,
             sizeof(float) * batch * C4_2_channel * C4_2_size * C4_2_size);
  cudaMalloc((void**)&d_C4_2_feature_map_padded,
             sizeof(float) * batch * C4_2_channel * (C4_2_size+2*conv4_3_padding_size) * (C4_2_size+2*conv4_3_padding_size));
  cudaMalloc((void**)&d_C4_3_feature_map,
             sizeof(float) * batch * C4_3_channel * C4_3_size * C4_3_size);
  cudaMalloc((void**)&d_S4_feature_map,
             sizeof(float) * batch * S4_channel * S4_size * S4_size);

  //////////BLOCK 5/////////////////////////////////
  cudaMalloc((void**)&d_S4_feature_map_padded,
             sizeof(float) * batch * S4_channel * (S4_size+2*conv5_1_padding_size) * (S4_size+2*conv5_1_padding_size));
  cudaMalloc((void**)&d_C5_1_feature_map,
             sizeof(float) * batch * C5_1_channel * C5_1_size * C5_1_size);
  cudaMalloc((void**)&d_C5_1_feature_map_padded,
             sizeof(float) * batch * C5_1_channel * (C5_1_size+2*conv5_2_padding_size) * (C5_1_size+2*conv5_2_padding_size));
  cudaMalloc((void**)&d_C5_2_feature_map,
             sizeof(float) * batch * C5_2_channel * C5_2_size * C5_2_size);
  cudaMalloc((void**)&d_C5_2_feature_map_padded,
             sizeof(float) * batch * C5_2_channel * (C5_2_size+2*conv5_3_padding_size) * (C5_2_size+2*conv5_3_padding_size));
  cudaMalloc((void**)&d_C5_3_feature_map,
             sizeof(float) * batch * C5_3_channel * C5_3_size * C5_3_size);
  cudaMalloc((void**)&d_S5_feature_map,
             sizeof(float) * batch * S5_channel * S5_size * S5_size);


  cudaMalloc((void**)&d_output, sizeof(float) * batch * output_size);
  cudaMalloc((void**)&d_predict_cuda, sizeof(int) * batch);

  // Copy Parameters
  //////////BLOCK 1/////////////////////////////////
  cudaMemcpy(d_conv1_1_weight, conv1_1_weight,
             sizeof(float) * conv1_1_in_channel * conv1_1_out_channel *
                 conv1_1_kernel_size * conv1_1_kernel_size,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv1_1_bias, conv1_1_bias, sizeof(float) * conv1_1_out_channel,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv1_2_weight, conv1_2_weight,
              sizeof(float) * conv1_2_in_channel * conv1_2_out_channel *
                  conv1_2_kernel_size * conv1_2_kernel_size,
              cudaMemcpyHostToDevice);
   cudaMemcpy(d_conv1_2_bias, conv1_2_bias, sizeof(float) * conv1_2_out_channel,
              cudaMemcpyHostToDevice);

  //////////BLOCK 2/////////////////////////////////
  cudaMemcpy(d_conv2_1_weight, conv2_1_weight,
             sizeof(float) * conv2_1_in_channel * conv2_1_out_channel *
                 conv2_1_kernel_size * conv2_1_kernel_size,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv2_1_bias, conv2_1_bias, sizeof(float) * conv2_1_out_channel,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv2_2_weight, conv2_2_weight,
              sizeof(float) * conv2_2_in_channel * conv2_2_out_channel *
                  conv2_2_kernel_size * conv2_2_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv2_2_bias, conv2_2_bias, sizeof(float) * conv2_2_out_channel,
              cudaMemcpyHostToDevice);

  //////////BLOCK 3/////////////////////////////////
  cudaMemcpy(d_conv3_1_weight, conv3_1_weight,
             sizeof(float) * conv3_1_in_channel * conv3_1_out_channel *
                 conv3_1_kernel_size * conv3_1_kernel_size,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv3_1_bias, conv3_1_bias, sizeof(float) * conv3_1_out_channel,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv3_2_weight, conv3_2_weight,
              sizeof(float) * conv3_2_in_channel * conv3_2_out_channel *
                  conv3_2_kernel_size * conv3_2_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv3_2_bias, conv3_2_bias, sizeof(float) * conv3_2_out_channel,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv3_3_weight, conv3_3_weight,
              sizeof(float) * conv3_3_in_channel * conv3_3_out_channel *
                  conv3_3_kernel_size * conv3_3_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv3_3_bias, conv3_3_bias, sizeof(float) * conv3_3_out_channel,
              cudaMemcpyHostToDevice);

  //////////BLOCK 4/////////////////////////////////
  cudaMemcpy(d_conv4_1_weight, conv4_1_weight,
             sizeof(float) * conv4_1_in_channel * conv4_1_out_channel *
                 conv4_1_kernel_size * conv4_1_kernel_size,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv4_1_bias, conv4_1_bias, sizeof(float) * conv4_1_out_channel,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv4_2_weight, conv4_2_weight,
              sizeof(float) * conv4_2_in_channel * conv4_2_out_channel *
                  conv4_2_kernel_size * conv4_2_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv4_2_bias, conv4_2_bias, sizeof(float) * conv4_2_out_channel,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv4_3_weight, conv4_3_weight,
              sizeof(float) * conv4_3_in_channel * conv4_3_out_channel *
                  conv4_3_kernel_size * conv4_3_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv4_3_bias, conv4_3_bias, sizeof(float) * conv4_3_out_channel,
              cudaMemcpyHostToDevice);

  //////////BLOCK 5/////////////////////////////////
  cudaMemcpy(d_conv5_1_weight, conv5_1_weight,
             sizeof(float) * conv5_1_in_channel * conv5_1_out_channel *
                 conv5_1_kernel_size * conv5_1_kernel_size,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv5_1_bias, conv5_1_bias, sizeof(float) * conv5_1_out_channel,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv5_2_weight, conv5_2_weight,
              sizeof(float) * conv5_2_in_channel * conv5_2_out_channel *
                  conv5_2_kernel_size * conv5_2_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv5_2_bias, conv5_2_bias, sizeof(float) * conv5_2_out_channel,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv5_3_weight, conv5_3_weight,
              sizeof(float) * conv5_3_in_channel * conv5_3_out_channel *
                  conv5_3_kernel_size * conv5_3_kernel_size,
              cudaMemcpyHostToDevice);
  cudaMemcpy(d_conv5_3_bias, conv5_3_bias, sizeof(float) * conv5_3_out_channel,
              cudaMemcpyHostToDevice);


  cudaMemcpy(d_fc1_weight, fc1_weight,
             sizeof(float) * fc1_in_channel * fc1_out_channel,
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_fc1_bias, fc1_bias, sizeof(float) * fc1_out_channel,
             cudaMemcpyHostToDevice);

  // copy input image
  size_t image_size = batch * input_size * input_size * input_channel;
  cudaMemcpy(d_image, image, image_size * sizeof(uint8_t),
             cudaMemcpyHostToDevice);
}

void vgg16_cuda::classify(int* predict, int batch) {
  // read logits back to cpu
  cudaMemcpy(output, d_output, sizeof(float) * output_size * batch,
             cudaMemcpyDeviceToHost);
  // Softmax
  softmax(output, predict, batch, output_size);
}

vgg16_cuda::~vgg16_cuda() {
  printf("========= Start Free ==========\n");
  cudaFree(d_conv1_1_weight);   
  cudaFree(d_conv1_2_weight);   
  cudaFree(d_conv2_1_weight);   
  cudaFree(d_conv2_2_weight);  
  cudaFree(d_conv3_1_weight);   
  cudaFree(d_conv3_2_weight);   
  cudaFree(d_conv3_3_weight);   
  cudaFree(d_conv4_1_weight);   
  cudaFree(d_conv4_2_weight);   
  cudaFree(d_conv4_3_weight); 
  cudaFree(d_conv5_1_weight);   
  cudaFree(d_conv5_2_weight);   
  cudaFree(d_conv5_3_weight);
  printf("========= Weights Freed ==========\n");
 
  cudaFree(d_conv1_1_bias);   
  cudaFree(d_conv1_2_bias);   
  cudaFree(d_conv2_1_bias);   
  cudaFree(d_conv2_2_bias);  
  cudaFree(d_conv3_1_bias);   
  cudaFree(d_conv3_2_bias);   
  cudaFree(d_conv3_3_bias);   
  cudaFree(d_conv4_1_bias);   
  cudaFree(d_conv4_2_bias);   
  cudaFree(d_conv4_3_bias); 
  cudaFree(d_conv5_1_bias);   
  cudaFree(d_conv5_2_bias);   
  cudaFree(d_conv5_3_bias);   
  printf("========= Biases Freed ==========\n");
   
  cudaFree(d_fc1_weight);     
  cudaFree(d_fc1_bias);        

  cudaFree(d_image);         
  cudaFree(d_input);
  printf("========= Image, Input Freed ==========\n");

  cudaFree(d_input_padded);          
  cudaFree(d_C1_1_feature_map); 
  cudaFree(d_C1_1_feature_map_padded); 
  cudaFree(d_C1_2_feature_map); 
  cudaFree(d_S1_feature_map); 
  printf("========= Feature Map 1 Freed ==========\n");

  cudaFree(d_S1_feature_map_padded); 
  cudaFree(d_C2_1_feature_map); 
  cudaFree(d_C2_1_feature_map_padded); 
  cudaFree(d_C2_2_feature_map); 
  cudaFree(d_S2_feature_map); 
  printf("========= Feature Map 2 Freed ==========\n");

  cudaFree(d_S2_feature_map_padded); 
  cudaFree(d_C3_1_feature_map); 
  cudaFree(d_C3_1_feature_map_padded); 
  cudaFree(d_C3_2_feature_map); 
  cudaFree(d_C3_2_feature_map_padded); 
  cudaFree(d_C3_3_feature_map); 
  cudaFree(d_S3_feature_map); 
  printf("========= Feature Map 3 Freed ==========\n");

  cudaFree(d_S3_feature_map_padded); 
  cudaFree(d_C4_1_feature_map); 
  cudaFree(d_C4_1_feature_map_padded); 
  cudaFree(d_C4_2_feature_map); 
  cudaFree(d_C4_2_feature_map_padded); 
  cudaFree(d_C4_3_feature_map); 
  cudaFree(d_S4_feature_map); 
  printf("========= Feature Map 4 Freed ==========\n");

  cudaFree(d_S4_feature_map_padded); 
  cudaFree(d_C5_1_feature_map); 
  cudaFree(d_C5_1_feature_map_padded); 
  cudaFree(d_C5_2_feature_map); 
  cudaFree(d_C5_2_feature_map_padded); 
  cudaFree(d_C5_3_feature_map); 
  cudaFree(d_S5_feature_map); 
  printf("========= Feature Map 5 Freed ==========\n");
 
  cudaFree(d_output);     
  printf("========= Output Freed ==========\n"); 
  cudaFree(d_predict_cuda);   
  printf("========= D_predict Freed ==========\n"); 
}

__global__ void serial_relu(float* feature_map, int size) {
    // relu
    for (int i = 0; i < size; i++) {
        if (feature_map[i] < 0.0) {
            feature_map[i] = 0.0;
        }
    }
    printf("============================= Relu Ended ===========================\n");
}

__global__ void serial_pool(float* input, float* output, int B, int C, int H, int W) {
  // Initilaize variable
  int scale = 2;
  int H_OUT = H / scale;
  int W_OUT = W / scale;
  // Max Pooling
  for (int b = 0; b < B; b++)
    for (int c = 0; c < C; c++)
      for (int h = 0; h < H; h += 2)
        for (int w = 0; w < W; w += 2) {
          // Init values
          int input_base = b * (C * H * W) + c * (H * W) + h * (W) + w;
          int max_sh = 0;
          int max_sw = 0;
          float max_val = -3.40282e+38;
          // Find maximum
          for (int sh = 0; sh < scale; sh++) {
            for (int sw = 0; sw < scale; sw++) {
              float val = input[input_base + sh * (W) + sw];
              if (val - max_val > 1.19209e-007) {
                max_val = val;
                max_sh = sh;
                max_sw = sw;
              }
            }
        }
          // Set output with max value
          int output_index = b * (C * H_OUT * W_OUT) + c * (H_OUT * W_OUT) +
                             (h / 2) * W_OUT + (w / 2);
          output[output_index] = max_val;
        }
  printf("======================== Pooling Ended =======================\n");
}

__global__ void serial_fc(float* input, float* output, float* weight, float* bias, int B, int IC, int OC) {
    // Fully Connected
    for (int b = 0; b < B; b++) {
        for (int oc = 0; oc < OC; oc++) {
            output[b * OC + oc] = bias[oc];
            for (int ic = 0; ic < IC; ic++) {
                output[b * OC + oc] += weight[oc * IC + ic] * input[b * IC + ic];
            }
        }
        printf("Batch %d : ", b);
        for (int i = 0; i < 10; i++) {
            printf("%f ", output[b * OC + i]);
        }
        printf("\n");
    }
    printf("============================= FC Ended =============================\n");
}




__global__ void serial_normalize(const uint8_t* const image, float* input, int input_size, int batch, int num_input_channels) {
    // Initialize variables
    float max_int = 255.0L;
    float mean = 0.5L;
    float var = 0.5L;

    // Normalize
    for (int i = 0; i < batch * num_input_channels * input_size * input_size; i++) {
        input[i] = image[i] / max_int;       // transforms.ToTensor();
        input[i] = (input[i] - mean) / var;  // transforms.Normalize();
    }

    for (int i = 0; i < 128; i++) {
        printf("Batch %d s first pixel value : %f\n", i, input[i * input_size * input_size * num_input_channels]);
    }
}

__global__ void serial_pad(float* input, float* input_padded, int B, int C, int H, int W, int P) {
    int H_OUT = H+2*P;
    int W_OUT = W+2*P;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    // Init values
                    int input_base = b * (C * H * W) + c * (H * W) + h * (W) + w;

                    // Set output with max value
                    int output_index = b * (C * H_OUT * W_OUT) + c * (H_OUT * W_OUT) + (h+P) * W_OUT + (w + P);

                    input_padded[output_index] = input[input_base];
                }
            }
        }
    }

    printf("========================= Padding Ended ===========================\n");
}

__global__ void serial_conv(float* input, float* output, float* weight,
                            float* bias, int B, int H, int W, int IC, int OC,
                            int K) {

    // Initialize variable
    int H_OUT = H - (K - 1);
    int W_OUT = W - (K - 1);
    // Convolution
    for (int b = 0; b < B; b++) {              // mini-batch
        for (int oc = 0; oc < OC; oc++) {      // Output Channel
            for (int h = 0; h < H_OUT; h++) {      // Height
                for (int w = 0; w < W_OUT; w++) {  // Width

                    int output_index = b * (OC * H_OUT * W_OUT) + oc * (H_OUT * W_OUT) + h * W_OUT + w;
                    output[output_index] = bias[oc];

                    for (int ic = 0; ic < IC; ic++) {
                        int input_base = b * (IC * H * W) + ic * (H * W) + h * (W) + w;
                        int kernel_base = oc * (IC * K * K) + ic * (K * K);

                        for (int kh = 0; kh < K; kh++) {
                            for (int kw = 0; kw < K; kw++) {
                                float val = input[input_base + kh * (W) + kw] * weight[kernel_base + kh * (K) + kw];
                                output[output_index] += val;
                            }
                        }
                    }
                }
            }
        }
    }
    printf("===================== Convolution Ended ========================\n");
}
