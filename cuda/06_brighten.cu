// Lecture 6: a 2D grid. Every thread changes one pixel.
#include "../common/check.h"

__global__ void brighten(unsigned char* img, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int p = img[y * w + x] + 40;
  img[y * w + x] = p > 255 ? 255 : p;
}

int main() {
  int w = 1920, h = 1080;
  std::vector<unsigned char> img(w * h);
  for (auto& p : img) p = rand() % 256;
  unsigned char* d = to_gpu(img);

  dim3 grid((w + 15) / 16, (h + 15) / 16);
  dim3 block(16, 16);
  brighten<<<grid, block>>>(d, w, h);
  CUDA(cudaGetLastError());

  auto got = to_cpu(d, w * h);
  bool ok = true;
  for (int i = 0; i < w * h; i++) ok &= got[i] == (img[i] + 40 > 255 ? 255 : img[i] + 40);
  return result("brighten: 1920 x 1080 pixels", ok);
}
