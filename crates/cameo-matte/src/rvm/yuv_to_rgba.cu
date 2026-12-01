// YUV 4:2:0 (NV12, or separate U and V planes) to RGBA8 with opaque alpha, for RVM's input,
// converted as the overlay's yuv.wgsl does it (chroma sited with the left pixel of each pair
// and between the rows, interpolated in between). Compiled to yuv_to_rgba.ptx, which is
// what cameo loads (see yuv_to_rgba.rs for how).

extern "C" __global__ void yuv_to_rgba(
    const unsigned char* y, unsigned int y_pitch,
    const unsigned char* u, const unsigned char* v, unsigned int c_pitch, unsigned int c_step,
    unsigned int width, unsigned int height, unsigned int cw, unsigned int ch,
    unsigned char* out,
    float r0, float r1, float r2, float r3,
    float g0, float g1, float g2, float g3,
    float b0, float b1, float b2, float b3)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;

    // Where this pixel falls among the chroma samples, and its four neighbours there.
    float sx = x * 0.5f;
    float sy = row * 0.5f - 0.25f;
    float fx0 = floorf(sx), fy0 = floorf(sy);
    float fx = sx - fx0, fy = sy - fy0;
    int x0 = min(max((int)fx0, 0), (int)cw - 1), x1 = min(max((int)fx0 + 1, 0), (int)cw - 1);
    int y0 = min(max((int)fy0, 0), (int)ch - 1), y1 = min(max((int)fy0 + 1, 0), (int)ch - 1);
    unsigned int a = y0 * c_pitch + x0 * c_step, b = y0 * c_pitch + x1 * c_step;
    unsigned int c = y1 * c_pitch + x0 * c_step, d = y1 * c_pitch + x1 * c_step;
    float cu = ((u[a] * (1.0f - fx) + u[b] * fx) * (1.0f - fy) + (u[c] * (1.0f - fx) + u[d] * fx) * fy) * (1.0f / 255.0f);
    float cv = ((v[a] * (1.0f - fx) + v[b] * fx) * (1.0f - fy) + (v[c] * (1.0f - fx) + v[d] * fx) * fy) * (1.0f / 255.0f);
    float cy = y[row * y_pitch + x] * (1.0f / 255.0f);

    float r = fminf(fmaxf(r0 * cy + r1 * cu + r2 * cv + r3, 0.0f), 1.0f);
    float g = fminf(fmaxf(g0 * cy + g1 * cu + g2 * cv + g3, 0.0f), 1.0f);
    float bl = fminf(fmaxf(b0 * cy + b1 * cu + b2 * cv + b3, 0.0f), 1.0f);
    uchar4 px = make_uchar4(__float2uint_rn(r * 255.0f), __float2uint_rn(g * 255.0f), __float2uint_rn(bl * 255.0f), 255);
    reinterpret_cast<uchar4*>(out)[row * width + x] = px;
}
