// =============================================================================
// forest3d — Native C++ Acceleration Library for tools/bake_assets.py
// =============================================================================
// Compiled automatically by bake_assets.py into tools/_bake_native.so:
//   g++ -O3 -std=c++17 -shared -fPIC tools/bake_native.cpp -Iinclude -lEGL -lOpenGL -o tools/_bake_native.so
//
// Provides:
//   1. QEM spatial-grid mesh decimation for woody trunks & branches
//   2. Connected-component stratified intact-card foliage decimation (LAI-preserving)
//   3. Volumetric 3D crown slice generator for LOD 2
//   4. Per-vertex canopy AO and wind-sway weight computation
//   5. Headless OpenGL 4.5 EGL 8x8 hemisphere octahedral impostor baker (4x MSAA)
//   6. Alpha-coverage-preserving mipmap generator + GPU BC7 (BPTC) compressor
//   7. Side-by-side LOD visual inspection renderer
// =============================================================================

#include "forest3d/PakFormat.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {

struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const Vec3& v) { return std::sqrt(dot3(v, v)); }
inline Vec3 norm3(const Vec3& v) {
    float l = len3(v);
    return (l > 1e-12f) ? v * (1.0f / l) : Vec3{0.0f, 1.0f, 0.0f};
}

// Symmetric 4x4 Quadric Error Metric (10 unique entries)
struct Quadric {
    double q[10] = {0};
    void addPlane(double a, double b, double c, double d, double w) {
        q[0] += w * a * a; q[1] += w * a * b; q[2] += w * a * c; q[3] += w * a * d;
        q[4] += w * b * b; q[5] += w * b * c; q[6] += w * b * d;
        q[7] += w * c * c; q[8] += w * c * d;
        q[9] += w * d * d;
    }
    void add(const Quadric& o) {
        for (int i = 0; i < 10; ++i) q[i] += o.q[i];
    }
    // Solve (A + reg*I) x = -b for optimal position inside cluster AABB
    bool solve(Vec3 fallback, Vec3 bmin, Vec3 bmax, Vec3& out) const {
        const double diag = (q[0] + q[4] + q[7]) / 3.0;
        const double reg = std::max(1e-7, diag * 1e-3);
        const double a00 = q[0] + reg, a01 = q[1], a02 = q[2];
        const double a11 = q[4] + reg, a12 = q[5];
        const double a22 = q[7] + reg;
        const double b0 = -(q[3] - reg * fallback.x);
        const double b1 = -(q[6] - reg * fallback.y);
        const double b2 = -(q[8] - reg * fallback.z);

        const double c00 = a11 * a22 - a12 * a12;
        const double c01 = a02 * a12 - a01 * a22;
        const double c02 = a01 * a12 - a02 * a11;
        const double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (std::fabs(det) < 1e-12) {
            out = fallback;
            return false;
        }
        const double invDet = 1.0 / det;
        const double c11 = a00 * a22 - a02 * a02;
        const double c12 = a01 * a02 - a00 * a12;
        const double c22 = a00 * a11 - a01 * a01;

        double x = (c00 * b0 + c01 * b1 + c02 * b2) * invDet;
        double y = (c01 * b0 + c11 * b1 + c12 * b2) * invDet;
        double z = (c02 * b0 + c12 * b1 + c22 * b2) * invDet;

        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            out = fallback;
            return false;
        }
        // Clamp softly within cluster bounds so no spikes shoot out
        out.x = static_cast<float>(std::clamp(x, static_cast<double>(bmin.x), static_cast<double>(bmax.x)));
        out.y = static_cast<float>(std::clamp(y, static_cast<double>(bmin.y), static_cast<double>(bmax.y)));
        out.z = static_cast<float>(std::clamp(z, static_cast<double>(bmin.z), static_cast<double>(bmax.z)));
        return true;
    }
    double eval(const Vec3& p) const {
        const double x = p.x, y = p.y, z = p.z;
        const double v = q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
                       + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
                       + q[7] * z * z + 2.0 * q[8] * z
                       + q[9];
        return v > 0.0 ? v : 0.0;
    }
};

struct CellKey {
    int32_t x, y, z;
    uint32_t compAndUv;
    bool operator==(const CellKey& o) const {
        return x == o.x && y == o.y && z == o.z && compAndUv == o.compAndUv;
    }
};

struct CellKeyHash {
    size_t operator()(const CellKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
        h ^= static_cast<uint64_t>(k.compAndUv) * 2654435761ull;
        return static_cast<size_t>(h);
    }
};

struct PosKey {
    int64_t x, y, z;
    bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct PosKeyHash {
    size_t operator()(const PosKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull;
        h ^= static_cast<uint64_t>(k.y) * 19349663ull;
        h ^= static_cast<uint64_t>(k.z) * 83492791ull;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

struct EmitKey {
    uint32_t wIdx;
    int32_t  qu, qv;
    bool operator==(const EmitKey& o) const { return wIdx == o.wIdx && qu == o.qu && qv == o.qv; }
};

struct EmitKeyHash {
    size_t operator()(const EmitKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.wIdx) * 2654435761ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.qu)) * 73856093ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.qv)) * 19349663ull;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

struct EdgeKeyHash {
    size_t operator()(uint64_t k) const noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdull;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ull;
        k ^= k >> 33;
        return static_cast<size_t>(k);
    }
};

inline uint64_t makeEdgeKey(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

// Disjoint-set union for fast connected components
struct DSU {
    std::vector<uint32_t> p;
    explicit DSU(uint32_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
    uint32_t find(uint32_t x) {
        while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
        return x;
    }
    void unite(uint32_t a, uint32_t b) {
        a = find(a); b = find(b);
        if (a != b) p[b] = a;
    }
};

// (DSU defined above)

// =============================================================================
// Headless OpenGL 4.5 EGL Impostor Baker & BC7 Compressor
// =============================================================================
struct GPUContext {
    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;
    GLuint prog = 0;
    GLuint previewProg = 0;
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLuint whiteTex = 0;
    bool initialized = false;
};

static GPUContext g_gpu;

GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[bake_native] Shader compile error:\n%s\n", log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

GLuint linkProgram(const char* vsSrc, const char* fsSrc) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[bake_native] Program link error:\n%s\n", log);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

const char* kImpostorVS = R"GLSL(
#version 450 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in float aAO;

uniform mat4 uViewProj;
uniform vec3 uSphereCenter;
uniform float uSphereRadius;

out vec3 vWorldNormal;
out vec3 vSphereNormal;
out vec2 vUV;
out float vAO;

void main() {
    gl_Position = uViewProj * vec4(aPos, 1.0);
    vWorldNormal = normalize(aNormal);
    vec3 rel = aPos - uSphereCenter;
    float rl = length(rel);
    vSphereNormal = (rl > 1e-5) ? (rel / rl) : vec3(0.0, 1.0, 0.0);
    vUV = aUV;
    vAO = aAO;
}
)GLSL";

const char* kImpostorFS = R"GLSL(
#version 450 core
in vec3 vWorldNormal;
in vec3 vSphereNormal;
in vec2 vUV;
in float vAO;

uniform sampler2D uAlbedoTex;
uniform vec4 uBaseColor;
uniform float uAlphaCutoff;
uniform float uIsFoliage;
uniform float uSliceClumpShade;

layout(location = 0) out vec4 outAlbedoAlpha;
layout(location = 1) out vec4 outNormalDepth;

void main() {
    vec4 tex = texture(uAlbedoTex, vUV, -0.75);
    float alpha = tex.a * uBaseColor.a;
    if (uAlphaCutoff > 0.0 && alpha < uAlphaCutoff) {
        discard;
    }
    vec3 n = normalize(vWorldNormal);
    if (!gl_FrontFacing) n = -n;
    // Bake gentle canopy self-shadowing (AO) into albedo for realistic depth
    float aoShade = mix(0.62, 1.0, clamp(vAO, 0.0, 1.0));
    if (uSliceClumpShade > 0.5) {
        aoShade *= mix(0.84, 1.12, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    }
    vec3 rgb = tex.rgb * uBaseColor.rgb * aoShade;
    outAlbedoAlpha = vec4(rgb, 1.0);

    // Blend geometric card normal toward crown sphere normal on foliage so distant
    // dynamic relighting responds smoothly to sun azimuth without harsh card seams
    if (uIsFoliage > 0.5) {
        n = normalize(mix(n, vSphereNormal, 0.45));
    }
    outNormalDepth = vec4(n * 0.5 + 0.5, gl_FragCoord.z);
}
)GLSL";

const char* kPreviewFS = R"GLSL(
#version 450 core
in vec3 vWorldNormal;
in vec3 vSphereNormal;
in vec2 vUV;
in float vAO;

uniform sampler2D uAlbedoTex;
uniform vec4 uBaseColor;
uniform float uAlphaCutoff;
uniform float uIsFoliage;
uniform vec3 uSunDir;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 tex = texture(uAlbedoTex, vUV, -0.75);
    float alpha = tex.a * uBaseColor.a;
    if (uAlphaCutoff > 0.0 && alpha < uAlphaCutoff) {
        discard;
    }
    vec3 n = normalize(vWorldNormal);
    if (!gl_FrontFacing) n = -n;
    if (uIsFoliage > 0.5) {
        n = normalize(mix(n, vSphereNormal, 0.30));
    }
    float ndl = max(dot(n, uSunDir), 0.0);
    float back = (uIsFoliage > 0.5) ? max(dot(-n, uSunDir), 0.0) * 0.30 : 0.0;
    float hemi = 0.5 + 0.5 * n.y;
    vec3 ambient = mix(vec3(0.20, 0.22, 0.18), vec3(0.42, 0.52, 0.65), hemi);
    float aoShade = mix(0.50, 1.0, clamp(vAO, 0.0, 1.0));
    vec3 lit = tex.rgb * uBaseColor.rgb * (ambient * aoShade + vec3(1.10, 1.04, 0.94) * (ndl * 0.85 + back) * aoShade);
    outColor = vec4(lit, 1.0);
}
)GLSL";

void makeOrthoLookAt(const Vec3& eye, const Vec3& center, const Vec3& upHint, float halfExt, float m[16]) {
    Vec3 f = norm3(center - eye);
    Vec3 r = cross3(f, upHint);
    if (len3(r) < 1e-5f) {
        r = cross3(f, Vec3{0.0f, 0.0f, -1.0f});
    }
    r = norm3(r);
    Vec3 u = cross3(r, f);

    const float invR = 1.0f / std::max(halfExt, 1e-5f);
    // Column-major OpenGL matrix: ortho [-halfExt, +halfExt]^2, depth [-halfExt, +halfExt] around center
    // z_eye = -dot(f, p - eye), center is at z_eye = -2*halfExt -> map [-3R, -R] or put eye at center + R*dir!
    // We place eye = center - f * (2.0 * halfExt), near = halfExt, far = 3.0 * halfExt:
    // z_ndc = (dot(f, p - eye) - 2*R) / R -> [-1, +1] maps to gl_FragCoord.z in [0, 1].
    std::memset(m, 0, sizeof(float) * 16);
    m[0]  = r.x * invR;
    m[4]  = r.y * invR;
    m[8]  = r.z * invR;
    m[12] = -dot3(r, center) * invR;

    m[1]  = u.x * invR;
    m[5]  = u.y * invR;
    m[9]  = u.z * invR;
    m[13] = -dot3(u, center) * invR;

    m[2]  = f.x * invR;
    m[6]  = f.y * invR;
    m[10] = f.z * invR;
    m[14] = -dot3(f, center) * invR;

    m[15] = 1.0f;
}

void makeOrthoBox(const Vec3& center,
                  const Vec3& rightAxis,
                  const Vec3& upAxis,
                  const Vec3& fwdAxis,
                  float halfW,
                  float halfH,
                  float halfD,
                  float m[16]) {
    const float invW = 1.0f / std::max(halfW, 1e-5f);
    const float invH = 1.0f / std::max(halfH, 1e-5f);
    const float invD = 1.0f / std::max(halfD, 1e-5f);
    std::memset(m, 0, sizeof(float) * 16);
    m[0]  = rightAxis.x * invW;
    m[4]  = rightAxis.y * invW;
    m[8]  = rightAxis.z * invW;
    m[12] = -dot3(rightAxis, center) * invW;

    m[1]  = upAxis.x * invH;
    m[5]  = upAxis.y * invH;
    m[9]  = upAxis.z * invH;
    m[13] = -dot3(upAxis, center) * invH;

    m[2]  = fwdAxis.x * invD;
    m[6]  = fwdAxis.y * invD;
    m[10] = fwdAxis.z * invD;
    m[14] = -dot3(fwdAxis, center) * invD;

    m[15] = 1.0f;
}

// Per-rectangle alpha edge dilation (strictly bounded inside [rx, rx+rw) x [ry, ry+rh))
void dilateRectRGBA(uint8_t* rgba, int atlasW, int rx, int ry, int rw, int rh, int iterations) {
    if (rw <= 0 || rh <= 0) return;
    std::vector<uint8_t> tmp(static_cast<size_t>(rw) * rh * 4u);
    std::vector<uint8_t> valid(static_cast<size_t>(rw) * rh, 0);
    for (int y = 0; y < rh; ++y) {
        for (int x = 0; x < rw; ++x) {
            const size_t ai = (static_cast<size_t>(ry + y) * atlasW + (rx + x)) * 4u;
            const size_t li = static_cast<size_t>(y) * rw + x;
            valid[li] = (rgba[ai + 3] > 16) ? 1 : 0;
            std::memcpy(&tmp[li * 4u], &rgba[ai], 4u);
        }
    }
    std::vector<uint8_t> nextValid = valid;
    static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (int it = 0; it < iterations; ++it) {
        bool anyFilled = false;
        for (int y = 0; y < rh; ++y) {
            for (int x = 0; x < rw; ++x) {
                const size_t li = static_cast<size_t>(y) * rw + x;
                if (valid[li]) continue;
                int sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int k = 0; k < 8; ++k) {
                    const int nx = x + dx[k];
                    const int ny = y + dy[k];
                    if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
                    const size_t nli = static_cast<size_t>(ny) * rw + nx;
                    if (!valid[nli]) continue;
                    const size_t nai = (static_cast<size_t>(ry + ny) * atlasW + (rx + nx)) * 4u;
                    sr += rgba[nai + 0];
                    sg += rgba[nai + 1];
                    sb += rgba[nai + 2];
                    ++cnt;
                }
                if (cnt > 0) {
                    tmp[li * 4u + 0] = static_cast<uint8_t>(sr / cnt);
                    tmp[li * 4u + 1] = static_cast<uint8_t>(sg / cnt);
                    tmp[li * 4u + 2] = static_cast<uint8_t>(sb / cnt);
                    nextValid[li] = 1;
                    anyFilled = true;
                }
            }
        }
        for (int y = 0; y < rh; ++y) {
            const size_t dstOff = (static_cast<size_t>(ry + y) * atlasW + rx) * 4u;
            const size_t srcOff = static_cast<size_t>(y) * rw * 4u;
            std::memcpy(&rgba[dstOff], &tmp[srcOff], static_cast<size_t>(rw) * 4u);
        }
        valid = nextValid;
        if (!anyFilled) break;
    }
}

// Per-tile alpha edge dilation: fills transparent pixels from opaque neighbors strictly inside each tile
void dilateTilesRGBA(uint8_t* albedo, uint8_t* normalDepth, int atlasW, int atlasH, int gridSize, int iterations) {
    const int tileW = atlasW / gridSize;
    const int tileH = atlasH / gridSize;
    std::vector<uint8_t> tmpA(albedo, albedo + atlasW * atlasH * 4);
    std::vector<uint8_t> tmpN(normalDepth, normalDepth + atlasW * atlasH * 4);
    std::vector<uint8_t> valid(atlasW * atlasH, 0);
    for (int i = 0; i < atlasW * atlasH; ++i) {
        valid[i] = (albedo[i * 4 + 3] > 8) ? 1 : 0;
    }
    std::vector<uint8_t> nextValid = valid;

    static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (int iter = 0; iter < iterations; ++iter) {
        bool anyFilled = false;
        for (int ty = 0; ty < gridSize; ++ty) {
            const int y0 = ty * tileH;
            const int y1 = y0 + tileH;
            for (int tx = 0; tx < gridSize; ++tx) {
                const int x0 = tx * tileW;
                const int x1 = x0 + tileW;
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        const int idx = y * atlasW + x;
                        if (valid[idx]) continue;
                        int sr = 0, sg = 0, sb = 0, snx = 0, sny = 0, snz = 0, sd = 0, cnt = 0;
                        for (int k = 0; k < 8; ++k) {
                            const int nx = x + dx[k];
                            const int ny = y + dy[k];
                            if (nx < x0 || nx >= x1 || ny < y0 || ny >= y1) continue;
                            const int nidx = ny * atlasW + nx;
                            if (!valid[nidx]) continue;
                            sr  += albedo[nidx * 4 + 0];
                            sg  += albedo[nidx * 4 + 1];
                            sb  += albedo[nidx * 4 + 2];
                            snx += normalDepth[nidx * 4 + 0];
                            sny += normalDepth[nidx * 4 + 1];
                            snz += normalDepth[nidx * 4 + 2];
                            sd  += normalDepth[nidx * 4 + 3];
                            ++cnt;
                        }
                        if (cnt > 0) {
                            tmpA[idx * 4 + 0] = static_cast<uint8_t>(sr / cnt);
                            tmpA[idx * 4 + 1] = static_cast<uint8_t>(sg / cnt);
                            tmpA[idx * 4 + 2] = static_cast<uint8_t>(sb / cnt);
                            // Keep alpha = 0 so silhouette mask stays exact!
                            tmpA[idx * 4 + 3] = albedo[idx * 4 + 3];
                            tmpN[idx * 4 + 0] = static_cast<uint8_t>(snx / cnt);
                            tmpN[idx * 4 + 1] = static_cast<uint8_t>(sny / cnt);
                            tmpN[idx * 4 + 2] = static_cast<uint8_t>(snz / cnt);
                            tmpN[idx * 4 + 3] = static_cast<uint8_t>(sd / cnt);
                            nextValid[idx] = 1;
                            anyFilled = true;
                        }
                    }
                }
            }
        }
        std::memcpy(albedo, tmpA.data(), tmpA.size());
        std::memcpy(normalDepth, tmpN.data(), tmpN.size());
        valid = nextValid;
        if (!anyFilled) break;
    }
}

// Single-image alpha edge dilation (for shared foliage/understory textures)
void dilateSingleImageRGBA(uint8_t* rgba, int w, int h, int iterations, bool repeatWrap = false) {
    std::vector<uint8_t> tmp(rgba, rgba + w * h * 4);
    std::vector<uint8_t> valid(w * h, 0);
    for (int i = 0; i < w * h; ++i) valid[i] = (rgba[i * 4 + 3] > 16) ? 1 : 0;
    std::vector<uint8_t> nextValid = valid;
    static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (int it = 0; it < iterations; ++it) {
        bool any = false;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int idx = y * w + x;
                if (valid[idx]) continue;
                int sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int k = 0; k < 8; ++k) {
                    int nx = x + dx[k], ny = y + dy[k];
                    if (repeatWrap) {
                        nx = (nx + w) % w;
                        ny = (ny + h) % h;
                    } else if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        continue;
                    }
                    int nidx = ny * w + nx;
                    if (!valid[nidx]) continue;
                    sr += rgba[nidx * 4 + 0];
                    sg += rgba[nidx * 4 + 1];
                    sb += rgba[nidx * 4 + 2];
                    ++cnt;
                }
                if (cnt > 0) {
                    tmp[idx * 4 + 0] = static_cast<uint8_t>(sr / cnt);
                    tmp[idx * 4 + 1] = static_cast<uint8_t>(sg / cnt);
                    tmp[idx * 4 + 2] = static_cast<uint8_t>(sb / cnt);
                    nextValid[idx] = 1;
                    any = true;
                }
            }
        }
        std::memcpy(rgba, tmp.data(), tmp.size());
        valid = nextValid;
        if (!any) break;
    }
}

// Compute alpha coverage fraction above threshold
float calcAlphaCoverage(const uint8_t* rgba, int w, int h, float cutoff) {
    const int thresh = static_cast<int>(cutoff * 255.0f);
    int pass = 0;
    const int total = w * h;
    for (int i = 0; i < total; ++i) {
        if (rgba[i * 4 + 3] >= thresh) ++pass;
    }
    return static_cast<float>(pass) / std::max(1, total);
}

// Downsample RGBA by 2x with alpha-weighted RGB and optional alpha-coverage preservation
void downsample2xRGBA(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh,
                      bool isAlphaCutout, float targetCoverage, float alphaCutoff) {
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            const int sx0 = std::min(sw - 1, x * 2);
            const int sy0 = std::min(sh - 1, y * 2);
            const int sx1 = std::min(sw - 1, x * 2 + 1);
            const int sy1 = std::min(sh - 1, y * 2 + 1);
            const int idxs[4] = {
                sy0 * sw + sx0, sy0 * sw + sx1,
                sy1 * sw + sx0, sy1 * sw + sx1
            };
            float r = 0, g = 0, b = 0, aSum = 0, wSum = 0;
            for (int k = 0; k < 4; ++k) {
                const uint8_t* p = src + idxs[k] * 4;
                const float a = p[3] / 255.0f;
                const float w = isAlphaCutout ? std::max(a, 0.01f) : 1.0f;
                r += p[0] * w;
                g += p[1] * w;
                b += p[2] * w;
                wSum += w;
                aSum += p[3];
            }
            uint8_t* o = dst + (y * dw + x) * 4;
            o[0] = static_cast<uint8_t>(std::clamp(r / wSum, 0.0f, 255.0f));
            o[1] = static_cast<uint8_t>(std::clamp(g / wSum, 0.0f, 255.0f));
            o[2] = static_cast<uint8_t>(std::clamp(b / wSum, 0.0f, 255.0f));
            o[3] = static_cast<uint8_t>(std::clamp(aSum * 0.25f, 0.0f, 255.0f));
        }
    }
    // Preserve alpha coverage across mip levels for foliage cutouts (Castano / The Witness method)
    if (isAlphaCutout && targetCoverage > 0.005f) {
        float lo = 0.5f, hi = 3.0f, bestScale = 1.0f;
        for (int it = 0; it < 8; ++it) {
            float mid = 0.5f * (lo + hi);
            int pass = 0;
            const int thresh = static_cast<int>(alphaCutoff * 255.0f);
            for (int i = 0; i < dw * dh; ++i) {
                int a = static_cast<int>(dst[i * 4 + 3] * mid);
                if (a >= thresh) ++pass;
            }
            float cov = static_cast<float>(pass) / std::max(1, dw * dh);
            bestScale = mid;
            if (cov < targetCoverage) lo = mid;
            else hi = mid;
        }
        for (int i = 0; i < dw * dh; ++i) {
            int a = static_cast<int>(std::lround(dst[i * 4 + 3] * bestScale));
            dst[i * 4 + 3] = static_cast<uint8_t>(std::clamp(a, 0, 255));
        }
    }
}

}  // namespace

// =============================================================================
// C ABI exported for Python ctypes
// =============================================================================
extern "C" {

// Decimate wood mesh via position-welded, spatially-stratified, topology-preserving
// Garland-Heckbert QEM edge collapse (preserves thin crown twigs & UV seams without fins).
// Caller allocates output buffers (size >= nVerts and nTris), returns outNVerts & outNTris.
int f3d_decimate_wood_qem(const float* verts, const float* norms, const float* uvs, uint32_t nVerts,
                          const uint32_t* tris, uint32_t nTris, uint32_t targetTris,
                          float* outVerts, float* outNorms, float* outUVs, uint32_t* outTris,
                          uint32_t* outNVerts, uint32_t* outNTris) {
    if (nVerts == 0 || nTris == 0) {
        *outNVerts = 0; *outNTris = 0;
        return 0;
    }
    if (nTris <= targetTris) {
        std::memcpy(outVerts, verts, nVerts * 3 * sizeof(float));
        std::memcpy(outNorms, norms, nVerts * 3 * sizeof(float));
        std::memcpy(outUVs, uvs, nVerts * 2 * sizeof(float));
        std::memcpy(outTris, tris, nTris * 3 * sizeof(uint32_t));
        *outNVerts = nVerts;
        *outNTris = nTris;
        return 0;
    }

    // 1. Measure AABB & weld coincident positions across UV seams (0.2 mm grid)
    Vec3 aabbMin{1e30f, 1e30f, 1e30f}, aabbMax{-1e30f, -1e30f, -1e30f};
    std::unordered_map<PosKey, uint32_t, PosKeyHash> posMap;
    posMap.reserve(nVerts);
    std::vector<uint32_t> origToWeld(nVerts, 0);
    std::vector<Vec3> wPos;
    wPos.reserve(nVerts);

    for (uint32_t i = 0; i < nVerts; ++i) {
        const float px = verts[i * 3 + 0];
        const float py = verts[i * 3 + 1];
        const float pz = verts[i * 3 + 2];
        aabbMin.x = std::min(aabbMin.x, px); aabbMin.y = std::min(aabbMin.y, py); aabbMin.z = std::min(aabbMin.z, pz);
        aabbMax.x = std::max(aabbMax.x, px); aabbMax.y = std::max(aabbMax.y, py); aabbMax.z = std::max(aabbMax.z, pz);
        const PosKey pk{
            static_cast<int64_t>(std::llround(static_cast<double>(px) * 5000.0)),
            static_cast<int64_t>(std::llround(static_cast<double>(py) * 5000.0)),
            static_cast<int64_t>(std::llround(static_cast<double>(pz) * 5000.0))
        };
        auto it = posMap.find(pk);
        if (it == posMap.end()) {
            const uint32_t wid = static_cast<uint32_t>(wPos.size());
            posMap.emplace(pk, wid);
            wPos.push_back({px, py, pz});
            origToWeld[i] = wid;
        } else {
            origToWeld[i] = it->second;
        }
    }
    const uint32_t nW = static_cast<uint32_t>(wPos.size());
    const Vec3 ext = aabbMax - aabbMin;
    const float diag = std::max(len3(ext), 1e-3f);

    struct WeldTri {
        uint32_t v[3];
        float    uv[3][2];
    };
    std::vector<WeldTri> wTris;
    wTris.reserve(nTris);
    for (uint32_t t = 0; t < nTris; ++t) {
        const uint32_t oi0 = tris[t * 3 + 0], oi1 = tris[t * 3 + 1], oi2 = tris[t * 3 + 2];
        if (oi0 >= nVerts || oi1 >= nVerts || oi2 >= nVerts) continue;
        const uint32_t a = origToWeld[oi0], b = origToWeld[oi1], c = origToWeld[oi2];
        if (a == b || b == c || c == a) continue;
        WeldTri wt;
        wt.v[0] = a; wt.v[1] = b; wt.v[2] = c;
        wt.uv[0][0] = uvs[oi0 * 2 + 0]; wt.uv[0][1] = uvs[oi0 * 2 + 1];
        wt.uv[1][0] = uvs[oi1 * 2 + 0]; wt.uv[1][1] = uvs[oi1 * 2 + 1];
        wt.uv[2][0] = uvs[oi2 * 2 + 0]; wt.uv[2][1] = uvs[oi2 * 2 + 1];
        wTris.push_back(wt);
    }
    if (wTris.empty()) {
        *outNVerts = 0; *outNTris = 0;
        return 0;
    }

    // 2. Connected components on welded mesh
    DSU dsu(nW);
    for (const auto& wt : wTris) {
        dsu.unite(wt.v[0], wt.v[1]);
        dsu.unite(wt.v[0], wt.v[2]);
    }
    std::unordered_map<uint32_t, uint32_t> rootMap;
    rootMap.reserve(nW / 8 + 16);
    std::vector<uint32_t> wComp(nW, 0);
    for (uint32_t i = 0; i < nW; ++i) {
        const uint32_t r = dsu.find(i);
        auto it = rootMap.find(r);
        if (it == rootMap.end()) {
            const uint32_t cid = static_cast<uint32_t>(rootMap.size());
            rootMap.emplace(r, cid);
            wComp[i] = cid;
        } else {
            wComp[i] = it->second;
        }
    }
    const uint32_t nComps = static_cast<uint32_t>(rootMap.size());
    std::vector<double> compArea(nComps, 0.0);
    std::vector<uint32_t> compTris(nComps, 0);
    std::vector<Vec3> compSum(nComps, {0, 0, 0});
    for (const auto& wt : wTris) {
        const Vec3& v0 = wPos[wt.v[0]];
        const Vec3& v1 = wPos[wt.v[1]];
        const Vec3& v2 = wPos[wt.v[2]];
        const uint32_t cid = wComp[wt.v[0]];
        compArea[cid] += 0.5 * static_cast<double>(len3(cross3(v1 - v0, v2 - v0)));
        compTris[cid]++;
        compSum[cid] = compSum[cid] + v0 + v1 + v2;
    }

    // 3. Hybrid area + 8x10x8 spatial crown component selection
    std::vector<uint8_t> keepComp(nComps, 1);
    if (nComps > 1 && static_cast<uint32_t>(wTris.size()) > targetTris * 2u) {
        uint32_t maxCompsKeep = 16u;
        uint32_t rawTriCap = 25000u;
        double areaShare = 1.0;
        if (targetTris >= 8000u) {
            maxCompsKeep = 3000u;
            rawTriCap = 240000u;
            areaShare = 0.60;
        } else if (targetTris >= 600u) {
            maxCompsKeep = 350u;
            rawTriCap = 85000u;
            areaShare = 0.70;
        }

        std::vector<uint32_t> order(nComps);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return compArea[a] > compArea[b];
        });

        double totalArea = 0.0;
        for (double a : compArea) totalArea += a;

        std::fill(keepComp.begin(), keepComp.end(), 0);
        uint32_t keptC = 0;
        uint32_t accTris = 0;
        double accArea = 0.0;

        // Phase A: keep largest structural trunk/limb components first
        const uint32_t phaseATriCap = (areaShare < 0.999) ? static_cast<uint32_t>(rawTriCap * areaShare) : rawTriCap;
        for (uint32_t cid : order) {
            if (keptC > 0 && (keptC >= maxCompsKeep || accTris >= phaseATriCap || (areaShare < 0.999 && accArea >= totalArea * 0.90))) {
                break;
            }
            if (keptC > 0 && accTris + compTris[cid] > rawTriCap) continue;
            keepComp[cid] = 1;
            accArea += compArea[cid];
            accTris += compTris[cid];
            ++keptC;
        }

        // Phase B: distribute remaining budget across an 8x10x8 spatial grid over the crown
        if (areaShare < 0.999 && keptC < maxCompsKeep && accTris < rawTriCap) {
            constexpr int GX = 8, GY = 10, GZ = 8;
            const float ix = (ext.x > 1e-4f) ? (GX / ext.x) : 0.0f;
            const float iy = (ext.y > 1e-4f) ? (GY / ext.y) : 0.0f;
            const float iz = (ext.z > 1e-4f) ? (GZ / ext.z) : 0.0f;
            std::vector<std::vector<uint32_t>> bins(GX * GY * GZ);
            for (uint32_t cid = 0; cid < nComps; ++cid) {
                if (keepComp[cid] || compTris[cid] == 0) continue;
                const float invN = 1.0f / static_cast<float>(compTris[cid] * 3u);
                const Vec3 ctr = compSum[cid] * invN;
                const int bx = std::clamp(static_cast<int>((ctr.x - aabbMin.x) * ix), 0, GX - 1);
                const int by = std::clamp(static_cast<int>((ctr.y - aabbMin.y) * iy), 0, GY - 1);
                const int bz = std::clamp(static_cast<int>((ctr.z - aabbMin.z) * iz), 0, GZ - 1);
                bins[(by * GZ + bz) * GX + bx].push_back(cid);
            }
            std::vector<size_t> activeBins;
            activeBins.reserve(bins.size());
            for (size_t b = 0; b < bins.size(); ++b) {
                if (bins[b].empty()) continue;
                std::sort(bins[b].begin(), bins[b].end(), [&](uint32_t a, uint32_t c) {
                    return compArea[a] > compArea[c];
                });
                activeBins.push_back(b);
            }
            uint32_t rng = 0x9E3779B9u ^ (nTris * 2654435761u);
            for (size_t i = activeBins.size(); i > 1; --i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                std::swap(activeBins[i - 1], activeBins[rng % i]);
            }
            std::vector<size_t> cursors(bins.size(), 0);
            bool progress = true;
            while (progress && keptC < maxCompsKeep && accTris < rawTriCap) {
                progress = false;
                for (size_t b : activeBins) {
                    if (keptC >= maxCompsKeep || accTris >= rawTriCap) break;
                    while (cursors[b] < bins[b].size()) {
                        const uint32_t cid = bins[b][cursors[b]++];
                        if (accTris + compTris[cid] <= rawTriCap) {
                            keepComp[cid] = 1;
                            accTris += compTris[cid];
                            ++keptC;
                            progress = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    // 4. Compact active welded vertices & triangles
    std::vector<int32_t> wRemap(nW, -1);
    std::vector<Vec3> pos;
    std::vector<uint32_t> vertComp;
    pos.reserve(std::min<size_t>(nW, 200000));
    vertComp.reserve(std::min<size_t>(nW, 200000));

    struct ActiveTri {
        uint32_t v[3];
        float    uv[3][2];
        uint8_t  dead = 0;
    };
    std::vector<ActiveTri> trisA;
    trisA.reserve(std::min<size_t>(wTris.size(), 260000));
    std::vector<uint32_t> liveCompTris(nComps, 0);

    auto mapActiveV = [&](uint32_t wid) -> uint32_t {
        if (wRemap[wid] < 0) {
            wRemap[wid] = static_cast<int32_t>(pos.size());
            pos.push_back(wPos[wid]);
            vertComp.push_back(wComp[wid]);
        }
        return static_cast<uint32_t>(wRemap[wid]);
    };

    for (const auto& wt : wTris) {
        const uint32_t cid = wComp[wt.v[0]];
        if (!keepComp[cid]) continue;
        ActiveTri at;
        at.v[0] = mapActiveV(wt.v[0]);
        at.v[1] = mapActiveV(wt.v[1]);
        at.v[2] = mapActiveV(wt.v[2]);
        std::memcpy(at.uv, wt.uv, sizeof(at.uv));
        at.dead = 0;
        trisA.push_back(at);
        liveCompTris[cid]++;
    }

    const uint32_t nV = static_cast<uint32_t>(pos.size());
    const uint32_t nT = static_cast<uint32_t>(trisA.size());
    if (nV == 0 || nT == 0) {
        *outNVerts = 0; *outNTris = 0;
        return 0;
    }

    // 5. Garland-Heckbert QEM Edge Collapse (skipped if already <= targetTris)
    if (nT > targetTris) {
        std::vector<Quadric> Q(nV);
        std::vector<std::vector<uint32_t>> vertTris(nV);
        std::unordered_map<uint64_t, uint32_t, EdgeKeyHash> edgeCount;
        std::unordered_map<uint64_t, uint32_t, EdgeKeyHash> edgeSampleTri;
        edgeCount.reserve(nT * 2u);
        edgeSampleTri.reserve(nT * 2u);

        for (uint32_t ti = 0; ti < nT; ++ti) {
            const auto& at = trisA[ti];
            const uint32_t a = at.v[0], b = at.v[1], c = at.v[2];
            vertTris[a].push_back(ti);
            vertTris[b].push_back(ti);
            vertTris[c].push_back(ti);
            const Vec3& v0 = pos[a];
            const Vec3& v1 = pos[b];
            const Vec3& v2 = pos[c];
            const Vec3 cr = cross3(v1 - v0, v2 - v0);
            const float area2 = len3(cr);
            if (area2 >= 1e-12f) {
                const Vec3 n = cr * (1.0f / area2);
                const double d = -(static_cast<double>(n.x) * v0.x + static_cast<double>(n.y) * v0.y + static_cast<double>(n.z) * v0.z);
                const double w = static_cast<double>(area2) * 0.5;
                Q[a].addPlane(n.x, n.y, n.z, d, w);
                Q[b].addPlane(n.x, n.y, n.z, d, w);
                Q[c].addPlane(n.x, n.y, n.z, d, w);
            }
            const uint64_t ek[3] = {makeEdgeKey(a, b), makeEdgeKey(b, c), makeEdgeKey(c, a)};
            for (int e = 0; e < 3; ++e) {
                auto it = edgeCount.find(ek[e]);
                if (it == edgeCount.end()) {
                    edgeCount.emplace(ek[e], 1u);
                    edgeSampleTri.emplace(ek[e], ti);
                } else {
                    it->second++;
                }
            }
        }

        // Add perpendicular boundary constraint planes on open edges (branch tips)
        for (const auto& kv : edgeCount) {
            if (kv.second != 1u) continue;
            const uint32_t a = static_cast<uint32_t>(kv.first >> 32);
            const uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFull);
            const auto& at = trisA[edgeSampleTri[kv.first]];
            const Vec3 fn = cross3(pos[at.v[1]] - pos[at.v[0]], pos[at.v[2]] - pos[at.v[0]]);
            const Vec3 ed = pos[b] - pos[a];
            const float el2 = dot3(ed, ed);
            if (el2 < 1e-12f || dot3(fn, fn) < 1e-16f) continue;
            const Vec3 pn = norm3(cross3(ed, fn));
            const double d = -(static_cast<double>(pn.x) * pos[a].x + static_cast<double>(pn.y) * pos[a].y + static_cast<double>(pn.z) * pos[a].z);
            const double w = 10.0 * static_cast<double>(el2);
            Q[a].addPlane(pn.x, pn.y, pn.z, d, w);
            Q[b].addPlane(pn.x, pn.y, pn.z, d, w);
        }

        struct EdgeCand {
            float    cost;
            uint32_t u, v;
            uint32_t verU, verV;
            bool operator>(const EdgeCand& o) const { return cost > o.cost; }
        };
        std::priority_queue<EdgeCand, std::vector<EdgeCand>, std::greater<EdgeCand>> heap;
        std::vector<uint32_t> vertVer(nV, 0);
        std::vector<uint8_t> vertDead(nV, 0);

        auto evalEdge = [&](uint32_t u, uint32_t v, Vec3& outPos, float& outCost) {
            Quadric qs = Q[u];
            qs.add(Q[v]);
            const Vec3& pu = pos[u];
            const Vec3& pv = pos[v];
            const Vec3 mid = (pu + pv) * 0.5f;
            const float pad = len3(pv - pu) * 0.10f;
            const Vec3 bmin{std::min(pu.x, pv.x) - pad, std::min(pu.y, pv.y) - pad, std::min(pu.z, pv.z) - pad};
            const Vec3 bmax{std::max(pu.x, pv.x) + pad, std::max(pu.y, pv.y) + pad, std::max(pu.z, pv.z) + pad};
            Vec3 opt = mid;
            qs.solve(mid, bmin, bmax, opt);
            const Vec3 cands[4] = {pu, pv, mid, opt};
            double bestE = 1e300;
            Vec3 bestP = mid;
            for (int k = 0; k < 4; ++k) {
                const double e = qs.eval(cands[k]);
                if (e < bestE) {
                    bestE = e;
                    bestP = cands[k];
                }
            }
            outPos = bestP;
            outCost = static_cast<float>(bestE);
        };

        for (const auto& kv : edgeCount) {
            const uint32_t u = static_cast<uint32_t>(kv.first >> 32);
            const uint32_t v = static_cast<uint32_t>(kv.first & 0xFFFFFFFFull);
            Vec3 pOpt;
            float cost = 0.0f;
            evalEdge(u, v, pOpt, cost);
            heap.push({cost, u, v, 0u, 0u});
        }
        edgeCount.clear();
        edgeSampleTri.clear();

        const uint32_t minCompKeepTris = (targetTris >= 8000u) ? 6u : 0u;
        const float maxStretchSq = (0.20f * diag) * (0.20f * diag);
        uint32_t liveTris = nT;
        std::vector<uint32_t> nbs;
        nbs.reserve(32);

        auto checkSide = [&](uint32_t mover, uint32_t other, const Vec3& pOpt) -> bool {
            for (uint32_t ti : vertTris[mover]) {
                const auto& at = trisA[ti];
                if (at.dead) continue;
                if (at.v[0] == other || at.v[1] == other || at.v[2] == other) continue;
                const Vec3 ov0 = pos[at.v[0]], ov1 = pos[at.v[1]], ov2 = pos[at.v[2]];
                const Vec3 nv0 = (at.v[0] == mover) ? pOpt : ov0;
                const Vec3 nv1 = (at.v[1] == mover) ? pOpt : ov1;
                const Vec3 nv2 = (at.v[2] == mover) ? pOpt : ov2;
                const Vec3 oldN = cross3(ov1 - ov0, ov2 - ov0);
                const Vec3 newN = cross3(nv1 - nv0, nv2 - nv0);
                const float newL2 = dot3(newN, newN);
                if (newL2 < 1e-12f) return false;
                const float oldL2 = dot3(oldN, oldN);
                if (oldL2 >= 1e-12f && dot3(oldN, newN) < 0.25f * std::sqrt(oldL2 * newL2)) return false;
                const float oe0 = dot3(ov1 - ov0, ov1 - ov0), oe1 = dot3(ov2 - ov1, ov2 - ov1), oe2 = dot3(ov0 - ov2, ov0 - ov2);
                const float ne0 = dot3(nv1 - nv0, nv1 - nv0), ne1 = dot3(nv2 - nv1, nv2 - nv1), ne2 = dot3(nv0 - nv2, nv0 - nv2);
                const float oldMaxE2 = std::max({oe0, oe1, oe2});
                const float newMaxE2 = std::max({ne0, ne1, ne2});
                if (newMaxE2 > std::max(oldMaxE2 * 9.0f, maxStretchSq)) return false;
            }
            return true;
        };

        while (!heap.empty() && liveTris > targetTris) {
            const EdgeCand cand = heap.top();
            heap.pop();
            const uint32_t u = cand.u, v = cand.v;
            if (u == v || vertDead[u] || vertDead[v] || cand.verU != vertVer[u] || cand.verV != vertVer[v]) continue;
            if (minCompKeepTris > 0u && liveCompTris[vertComp[u]] <= minCompKeepTris) continue;

            Vec3 pOpt;
            float dummyCost = 0.0f;
            evalEdge(u, v, pOpt, dummyCost);
            if (!checkSide(u, v, pOpt) || !checkSide(v, u, pOpt)) continue;

            // Accept collapse: v -> u
            pos[u] = pOpt;
            Q[u].add(Q[v]);
            vertVer[u]++;
            vertDead[v] = 1;

            // Prune dead tris from vertTris[u] before merging to keep lists compact
            size_t wr = 0;
            for (size_t i = 0; i < vertTris[u].size(); ++i) {
                const uint32_t ti = vertTris[u][i];
                if (!trisA[ti].dead) vertTris[u][wr++] = ti;
            }
            vertTris[u].resize(wr);

            const uint32_t cid = vertComp[u];
            for (uint32_t ti : vertTris[v]) {
                auto& at = trisA[ti];
                if (at.dead) continue;
                bool hasU = false;
                for (int k = 0; k < 3; ++k) {
                    if (at.v[k] == u) hasU = true;
                    if (at.v[k] == v) at.v[k] = u;
                }
                if (hasU || at.v[0] == at.v[1] || at.v[1] == at.v[2] || at.v[2] == at.v[0]) {
                    at.dead = 1;
                    if (liveTris > 0) --liveTris;
                    if (liveCompTris[cid] > 0) --liveCompTris[cid];
                } else {
                    vertTris[u].push_back(ti);
                }
            }
            vertTris[v].clear();

            // Push updated incident edges for u
            nbs.clear();
            for (uint32_t ti : vertTris[u]) {
                const auto& at = trisA[ti];
                if (at.dead) continue;
                for (int k = 0; k < 3; ++k) {
                    const uint32_t nb = at.v[k];
                    if (nb != u && !vertDead[nb]) nbs.push_back(nb);
                }
            }
            std::sort(nbs.begin(), nbs.end());
            nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());
            const uint32_t vu = vertVer[u];
            for (uint32_t nb : nbs) {
                Vec3 np;
                float nc = 0.0f;
                evalEdge(u, nb, np, nc);
                heap.push({nc, u, nb, vu, vertVer[nb]});
            }
        }
    }

    // 6. Accumulate smooth area-weighted normals on surviving welded vertices
    std::vector<Vec3> wNorm(nV, {0.0f, 0.0f, 0.0f});
    uint32_t outNT = 0;
    for (const auto& at : trisA) {
        if (at.dead) continue;
        const Vec3 fn = cross3(pos[at.v[1]] - pos[at.v[0]], pos[at.v[2]] - pos[at.v[0]]);
        if (dot3(fn, fn) < 1e-14f) continue;
        wNorm[at.v[0]] = wNorm[at.v[0]] + fn;
        wNorm[at.v[1]] = wNorm[at.v[1]] + fn;
        wNorm[at.v[2]] = wNorm[at.v[2]] + fn;
        ++outNT;
    }
    if (outNT == 0 || outNT > nTris) {
        *outNVerts = 0; *outNTris = 0;
        return -1;
    }

    // 7. Seam-preserving output emission (dedup by (weldedIdx, quantUV))
    auto emitMesh = [&](bool splitSeams, uint32_t& emittedNV, uint32_t& emittedNT) -> bool {
        emittedNV = 0;
        emittedNT = 0;
        std::unordered_map<EmitKey, uint32_t, EmitKeyHash> emitMap;
        emitMap.reserve(std::min<size_t>(nV * 2u, nVerts));
        for (const auto& at : trisA) {
            if (at.dead) continue;
            const Vec3 fn = cross3(pos[at.v[1]] - pos[at.v[0]], pos[at.v[2]] - pos[at.v[0]]);
            if (dot3(fn, fn) < 1e-14f) continue;
            uint32_t idx[3];
            for (int k = 0; k < 3; ++k) {
                const uint32_t wi = at.v[k];
                const EmitKey ek = splitSeams
                    ? EmitKey{wi, static_cast<int32_t>(std::lround(at.uv[k][0] * 2048.0f)),
                                  static_cast<int32_t>(std::lround(at.uv[k][1] * 2048.0f))}
                    : EmitKey{wi, 0, 0};
                auto it = emitMap.find(ek);
                if (it == emitMap.end()) {
                    if (emittedNV >= nVerts) return false;
                    const uint32_t ov = emittedNV++;
                    emitMap.emplace(ek, ov);
                    outVerts[ov * 3 + 0] = pos[wi].x;
                    outVerts[ov * 3 + 1] = pos[wi].y;
                    outVerts[ov * 3 + 2] = pos[wi].z;
                    const Vec3 nn = (len3(wNorm[wi]) > 1e-10f) ? norm3(wNorm[wi]) : Vec3{0.0f, 1.0f, 0.0f};
                    outNorms[ov * 3 + 0] = nn.x;
                    outNorms[ov * 3 + 1] = nn.y;
                    outNorms[ov * 3 + 2] = nn.z;
                    outUVs[ov * 2 + 0] = at.uv[k][0];
                    outUVs[ov * 2 + 1] = at.uv[k][1];
                    idx[k] = ov;
                } else {
                    idx[k] = it->second;
                }
            }
            outTris[emittedNT * 3 + 0] = idx[0];
            outTris[emittedNT * 3 + 1] = idx[1];
            outTris[emittedNT * 3 + 2] = idx[2];
            ++emittedNT;
        }
        return true;
    };

    uint32_t nv = 0, nt = 0;
    if (!emitMesh(true, nv, nt)) {
        if (!emitMesh(false, nv, nt)) {
            *outNVerts = 0; *outNTris = 0;
            return -1;
        }
    }
    *outNVerts = nv;
    *outNTris = nt;
    return 0;
}

// Stratified intact-card foliage decimation preserving whole cards + total LAI via card scaling.
int f3d_decimate_foliage_cards(const float* verts, const float* norms, const float* uvs, uint32_t nVerts,
                               const uint32_t* tris, uint32_t nTris, uint32_t targetTris,
                               float maxScaleBoost,
                               float* outVerts, float* outNorms, float* outUVs, uint32_t* outTris,
                               uint32_t* outNVerts, uint32_t* outNTris) {
    if (nVerts == 0 || nTris == 0) {
        *outNVerts = 0; *outNTris = 0;
        return 0;
    }
    if (nTris <= targetTris) {
        std::memcpy(outVerts, verts, nVerts * 3 * sizeof(float));
        std::memcpy(outNorms, norms, nVerts * 3 * sizeof(float));
        std::memcpy(outUVs, uvs, nVerts * 2 * sizeof(float));
        std::memcpy(outTris, tris, nTris * 3 * sizeof(uint32_t));
        *outNVerts = nVerts;
        *outNTris = nTris;
        return 0;
    }

    DSU dsu(nVerts);
    for (uint32_t t = 0; t < nTris; ++t) {
        const uint32_t a = tris[t * 3 + 0], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
        if (a < nVerts && b < nVerts && c < nVerts) {
            dsu.unite(a, b);
            dsu.unite(a, c);
        }
    }

    std::unordered_map<uint32_t, uint32_t> rootToComp;
    rootToComp.reserve(nTris / 2 + 1);
    std::vector<uint32_t> vertComp(nVerts, 0);
    for (uint32_t i = 0; i < nVerts; ++i) {
        uint32_t r = dsu.find(i);
        auto it = rootToComp.find(r);
        if (it == rootToComp.end()) {
            uint32_t cid = static_cast<uint32_t>(rootToComp.size());
            rootToComp.emplace(r, cid);
            vertComp[i] = cid;
        } else {
            vertComp[i] = it->second;
        }
    }

    const uint32_t nComps = static_cast<uint32_t>(rootToComp.size());
    struct CompInfo {
        std::vector<uint32_t> triIds;
        Vec3 centroid{0, 0, 0};
        uint32_t vCount = 0;
        float area = 0.0f;
        float score = 0.0f;
    };
    std::vector<CompInfo> comps(nComps);
    Vec3 cloudMean{0, 0, 0};
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};

    for (uint32_t i = 0; i < nVerts; ++i) {
        Vec3 p{verts[i * 3], verts[i * 3 + 1], verts[i * 3 + 2]};
        cloudMean = cloudMean + p;
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
        auto& ci = comps[vertComp[i]];
        ci.centroid = ci.centroid + p;
        ci.vCount++;
    }
    cloudMean = cloudMean * (1.0f / std::max(1u, nVerts));

    float totalInputArea = 0.0f;
    for (uint32_t t = 0; t < nTris; ++t) {
        const uint32_t i0 = tris[t * 3 + 0], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
        if (i0 >= nVerts || i1 >= nVerts || i2 >= nVerts) continue;
        Vec3 v0{verts[i0 * 3], verts[i0 * 3 + 1], verts[i0 * 3 + 2]};
        Vec3 v1{verts[i1 * 3], verts[i1 * 3 + 1], verts[i1 * 3 + 2]};
        Vec3 v2{verts[i2 * 3], verts[i2 * 3 + 1], verts[i2 * 3 + 2]};
        float a = 0.5f * len3(cross3(v1 - v0, v2 - v0));
        auto& ci = comps[vertComp[i0]];
        ci.triIds.push_back(t);
        ci.area += a;
        totalInputArea += a;
    }

    // Spatial stratification into 12x16x12 crown cells so retained cards cover the full volume evenly
    constexpr int GX = 12, GY = 16, GZ = 12;
    const Vec3 ext = bmax - bmin;
    const float ix = (ext.x > 1e-4f) ? (GX / ext.x) : 0.0f;
    const float iy = (ext.y > 1e-4f) ? (GY / ext.y) : 0.0f;
    const float iz = (ext.z > 1e-4f) ? (GZ / ext.z) : 0.0f;

    std::vector<std::vector<uint32_t>> bins(GX * GY * GZ);
    for (uint32_t c = 0; c < nComps; ++c) {
        auto& ci = comps[c];
        if (ci.triIds.empty() || ci.vCount == 0) continue;
        ci.centroid = ci.centroid * (1.0f / ci.vCount);
        float distOut = len3(ci.centroid - cloudMean);
        // Prefer larger cards and outer silhouette cards, deterministic hash tiebreak
        uint32_t h = (c * 2654435761u) ^ (c >> 7);
        float jitter = static_cast<float>(h & 0xFFFFu) / 65535.0f;
        ci.score = (0.35f + distOut) * std::sqrt(std::max(ci.area, 1e-6f)) * (0.85f + 0.30f * jitter);

        int bx = std::clamp(static_cast<int>((ci.centroid.x - bmin.x) * ix), 0, GX - 1);
        int by = std::clamp(static_cast<int>((ci.centroid.y - bmin.y) * iy), 0, GY - 1);
        int bz = std::clamp(static_cast<int>((ci.centroid.z - bmin.z) * iz), 0, GZ - 1);
        bins[(by * GZ + bz) * GX + bx].push_back(c);
    }

    for (auto& bin : bins) {
        if (bin.size() > 1) {
            std::sort(bin.begin(), bin.end(), [&](uint32_t a, uint32_t b) {
                return comps[a].score > comps[b].score;
            });
        }
    }

    // Collect non-empty spatial strata and deterministically shuffle them so small
    // targetTris budgets (e.g., LOD 1 & LOD 2) sample the ENTIRE 3D crown evenly
    // rather than filling up strictly from the bottom (by == 0) slice.
    std::vector<size_t> activeBins;
    activeBins.reserve(bins.size());
    for (size_t b = 0; b < bins.size(); ++b) {
        if (!bins[b].empty()) activeBins.push_back(b);
    }
    uint32_t rng = 0xA341316Cu ^ (nTris * 2654435761u);
    for (size_t i = activeBins.size(); i > 1; --i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const size_t j = rng % i;
        std::swap(activeBins[i - 1], activeBins[j]);
    }

    // Round-robin pick from shuffled non-empty spatial strata until targetTris is met
    std::vector<uint8_t> keepComp(nComps, 0);
    std::vector<size_t> cursors(bins.size(), 0);
    uint32_t keptTris = 0;
    bool progress = true;
    while (keptTris < targetTris && progress) {
        progress = false;
        for (size_t bi = 0; bi < activeBins.size() && keptTris < targetTris; ++bi) {
            const size_t b = activeBins[bi];
            if (cursors[b] < bins[b].size()) {
                uint32_t cid = bins[b][cursors[b]++];
                keepComp[cid] = 1;
                keptTris += static_cast<uint32_t>(comps[cid].triIds.size());
                progress = true;
            }
        }
    }

    // Compute exact surface-area-conserving scale factor for retained cards
    float keptOrigArea = 0.0f;
    for (uint32_t c = 0; c < nComps; ++c) {
        if (keepComp[c]) keptOrigArea += comps[c].area;
    }
    const float areaRatio = totalInputArea / std::max(keptOrigArea, 1e-6f);
    const float baseScale = std::clamp(std::sqrt(areaRatio) * 0.96f, 1.0f, std::max(1.0f, maxScaleBoost));
    const float maxAllowedR = std::clamp(std::max(ext.x, ext.z) * 0.14f, 0.20f, 0.65f);

    std::vector<int32_t> vRemap(nVerts, -1);
    uint32_t nv = 0, nt = 0;
    for (uint32_t c = 0; c < nComps; ++c) {
        if (!keepComp[c]) continue;
        const Vec3 pivot = comps[c].centroid;
        const float compR = std::sqrt(std::max(comps[c].area, 1e-6f));
        const float effScale = std::min(baseScale, std::max(1.0f, maxAllowedR / std::max(compR, 1e-4f)));
        for (uint32_t t : comps[c].triIds) {
            for (int k = 0; k < 3; ++k) {
                const uint32_t vi = tris[t * 3 + k];
                if (vRemap[vi] < 0) {
                    vRemap[vi] = static_cast<int32_t>(nv);
                    Vec3 p{verts[vi * 3], verts[vi * 3 + 1], verts[vi * 3 + 2]};
                    // Only scale normal-sized cards (avoid blowing up huge merged clusters)
                    Vec3 scaled = (comps[c].triIds.size() <= 32)
                                      ? (pivot + (p - pivot) * effScale)
                                      : p;
                    scaled.x = std::clamp(scaled.x, bmin.x - ext.x * 0.05f, bmax.x + ext.x * 0.05f);
                    scaled.y = std::clamp(scaled.y, bmin.y, bmax.y + ext.y * 0.05f);
                    scaled.z = std::clamp(scaled.z, bmin.z - ext.z * 0.05f, bmax.z + ext.z * 0.05f);
                    outVerts[nv * 3 + 0] = scaled.x;
                    outVerts[nv * 3 + 1] = scaled.y;
                    outVerts[nv * 3 + 2] = scaled.z;
                    outNorms[nv * 3 + 0] = norms[vi * 3 + 0];
                    outNorms[nv * 3 + 1] = norms[vi * 3 + 1];
                    outNorms[nv * 3 + 2] = norms[vi * 3 + 2];
                    outUVs[nv * 2 + 0]   = uvs[vi * 2 + 0];
                    outUVs[nv * 2 + 1]   = uvs[vi * 2 + 1];
                    ++nv;
                }
                outTris[nt * 3 + k] = static_cast<uint32_t>(vRemap[vi]);
            }
            ++nt;
        }
    }
    *outNVerts = nv;
    *outNTris = nt;
    return 0;
}

// Scale individual small foliage cards around their connected-component centroids
// for sub-pixel survival during LOD 2 crown-slice and LOD 3 impostor baking.
int f3d_scale_foliage_cards(const float* verts, const uint32_t* tris,
                            uint32_t nVerts, uint32_t nTris,
                            float scaleFactor, float maxCardR,
                            float* outVerts) {
    if (!verts || !tris || !outVerts || nVerts == 0) return 0;
    std::memcpy(outVerts, verts, static_cast<size_t>(nVerts) * 3u * sizeof(float));
    if (nTris == 0 || scaleFactor <= 1.001f) return 0;

    DSU dsu(nVerts);
    for (uint32_t t = 0; t < nTris; ++t) {
        const uint32_t a = tris[t * 3 + 0], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
        if (a < nVerts && b < nVerts && c < nVerts) {
            dsu.unite(a, b);
            dsu.unite(a, c);
        }
    }

    std::unordered_map<uint32_t, uint32_t> rootToComp;
    rootToComp.reserve(nTris / 2 + 1);
    std::vector<uint32_t> vertComp(nVerts, 0);
    for (uint32_t i = 0; i < nVerts; ++i) {
        const uint32_t r = dsu.find(i);
        auto it = rootToComp.find(r);
        if (it == rootToComp.end()) {
            const uint32_t cid = static_cast<uint32_t>(rootToComp.size());
            rootToComp.emplace(r, cid);
            vertComp[i] = cid;
        } else {
            vertComp[i] = it->second;
        }
    }

    struct CompStat {
        Vec3 centroid{0, 0, 0};
        uint32_t vCount = 0;
        uint32_t triCount = 0;
        float area = 0.0f;
    };
    std::vector<CompStat> comps(rootToComp.size());
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0; i < nVerts; ++i) {
        Vec3 p{verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
        auto& ci = comps[vertComp[i]];
        ci.centroid = ci.centroid + p;
        ci.vCount++;
    }
    for (uint32_t t = 0; t < nTris; ++t) {
        const uint32_t i0 = tris[t * 3 + 0], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
        if (i0 >= nVerts || i1 >= nVerts || i2 >= nVerts) continue;
        Vec3 v0{verts[i0 * 3], verts[i0 * 3 + 1], verts[i0 * 3 + 2]};
        Vec3 v1{verts[i1 * 3], verts[i1 * 3 + 1], verts[i1 * 3 + 2]};
        Vec3 v2{verts[i2 * 3], verts[i2 * 3 + 1], verts[i2 * 3 + 2]};
        auto& ci = comps[vertComp[i0]];
        ci.triCount++;
        ci.area += 0.5f * len3(cross3(v1 - v0, v2 - v0));
    }

    const Vec3 ext = bmax - bmin;
    for (auto& ci : comps) {
        if (ci.vCount > 0) ci.centroid = ci.centroid * (1.0f / ci.vCount);
    }
    for (uint32_t i = 0; i < nVerts; ++i) {
        const auto& ci = comps[vertComp[i]];
        if (ci.triCount == 0 || ci.triCount > 32) continue;
        const float compR = std::sqrt(std::max(ci.area, 1e-6f));
        const float effScale = std::min(scaleFactor, std::max(1.0f, maxCardR / std::max(compR, 1e-4f)));
        if (effScale <= 1.001f) continue;
        Vec3 p{verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
        Vec3 s = ci.centroid + (p - ci.centroid) * effScale;
        s.x = std::clamp(s.x, bmin.x - ext.x * 0.05f, bmax.x + ext.x * 0.05f);
        s.y = std::clamp(s.y, bmin.y, bmax.y + ext.y * 0.05f);
        s.z = std::clamp(s.z, bmin.z - ext.z * 0.05f, bmax.z + ext.z * 0.05f);
        outVerts[i * 3 + 0] = s.x;
        outVerts[i * 3 + 1] = s.y;
        outVerts[i * 3 + 2] = s.z;
    }
    return 0;
}

// Generate LOD 2 volumetric 3D crown slices from a foliage vertex cloud.
// Emits intersecting crossed cards occupying the true 3D crown volume (~100-220 tris).
int f3d_generate_lod2_crown_slices(const float* foliageVerts, uint32_t nFoliageVerts,
                                   uint32_t maxSliceQuads,
                                   float* outVerts, float* outNorms, float* outUVs, uint32_t* outTris,
                                   uint32_t* outNVerts, uint32_t* outNTris) {
    if (nFoliageVerts < 3 || maxSliceQuads == 0) {
        *outNVerts = 0; *outNTris = 0;
        return 0;
    }
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    Vec3 mean{0, 0, 0};
    for (uint32_t i = 0; i < nFoliageVerts; ++i) {
        Vec3 p{foliageVerts[i * 3], foliageVerts[i * 3 + 1], foliageVerts[i * 3 + 2]};
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
        mean = mean + p;
    }
    mean = mean * (1.0f / nFoliageVerts);
    const Vec3 ext = bmax - bmin;
    const float maxExt = std::max({ext.x, ext.y, ext.z, 0.05f});

    // Target roughly maxSliceQuads / 2 occupied 3D crown clusters (each gets 2 crossed quads)
    const int targetClusters = std::max(4, static_cast<int>(maxSliceQuads / 2));
    const float vol = std::max(ext.x, 0.05f) * std::max(ext.y, 0.05f) * std::max(ext.z, 0.05f);
    float cellSize = std::cbrt(vol / std::max(1.0f, static_cast<float>(targetClusters) * 1.6f));
    cellSize = std::clamp(cellSize, maxExt * 0.10f, maxExt * 0.45f);

    struct VoxelAcc {
        Vec3 sum{0, 0, 0};
        Vec3 vmin{1e30f, 1e30f, 1e30f};
        Vec3 vmax{-1e30f, -1e30f, -1e30f};
        uint32_t count = 0;
    };
    std::unordered_map<CellKey, VoxelAcc, CellKeyHash> vox;
    const float invCell = 1.0f / cellSize;
    for (uint32_t i = 0; i < nFoliageVerts; ++i) {
        Vec3 p{foliageVerts[i * 3], foliageVerts[i * 3 + 1], foliageVerts[i * 3 + 2]};
        CellKey k{
            static_cast<int32_t>(std::floor((p.x - bmin.x) * invCell)),
            static_cast<int32_t>(std::floor((p.y - bmin.y) * invCell)),
            static_cast<int32_t>(std::floor((p.z - bmin.z) * invCell)),
            0
        };
        auto& a = vox[k];
        a.sum = a.sum + p;
        a.vmin.x = std::min(a.vmin.x, p.x); a.vmin.y = std::min(a.vmin.y, p.y); a.vmin.z = std::min(a.vmin.z, p.z);
        a.vmax.x = std::max(a.vmax.x, p.x); a.vmax.y = std::max(a.vmax.y, p.y); a.vmax.z = std::max(a.vmax.z, p.z);
        a.count++;
    }

    struct Cluster { Vec3 center; float halfW; float halfH; uint32_t count; };
    std::vector<Cluster> clusters;
    clusters.reserve(vox.size());
    for (auto& kv : vox) {
        const auto& a = kv.second;
        const float lx = 0.5f * (a.vmax.x - a.vmin.x);
        const float ly = 0.5f * (a.vmax.y - a.vmin.y);
        const float lz = 0.5f * (a.vmax.z - a.vmin.z);
        // Fit each slice quad tightly to the local foliage spread inside this voxel
        // so conical conifer tops & narrow saplings keep their true silhouette.
        const float hw = std::clamp(std::max(lx, lz) * 1.15f, cellSize * 0.24f, cellSize * 0.54f);
        const float hh = std::clamp(ly * 1.15f, cellSize * 0.24f, cellSize * 0.54f);
        clusters.push_back({a.sum * (1.0f / a.count), hw, hh, a.count});
    }
    std::sort(clusters.begin(), clusters.end(), [](const Cluster& a, const Cluster& b) {
        return a.count > b.count;
    });
    if (static_cast<int>(clusters.size()) > targetClusters) {
        clusters.resize(targetClusters);
    }

    uint32_t nv = 0, nt = 0;
    for (size_t ci = 0; ci < clusters.size(); ++ci) {
        const Vec3 c = clusters[ci].center;
        const float hw = clusters[ci].halfW;
        const float hh = clusters[ci].halfH;
        const Vec3 outN = norm3(c - mean);
        const float angle0 = static_cast<float>(ci) * 1.17f;

        // Emit 2 crossed volumetric cards per crown cell (angled 90 deg apart + slight pitch)
        for (int q = 0; q < 2; ++q) {
            const float ang = angle0 + q * 1.5707963f;
            const float tilt = (q == 0) ? 0.22f : -0.22f;
            Vec3 right{std::cos(ang), tilt * 0.35f, std::sin(ang)};
            right = norm3(right) * hw;
            Vec3 up{-std::sin(ang) * tilt, 1.0f, std::cos(ang) * tilt};
            up = norm3(up) * hh;

            Vec3 corners[4] = {
                c - right - up,
                c + right - up,
                c + right + up,
                c - right + up
            };
            // Keep volumetric crown slices strictly within the real foliage Y envelope
            for (int k = 0; k < 4; ++k) {
                corners[k].x = std::clamp(corners[k].x, bmin.x - hw * 0.25f, bmax.x + hw * 0.25f);
                corners[k].y = std::clamp(corners[k].y, bmin.y, bmax.y);
                corners[k].z = std::clamp(corners[k].z, bmin.z - hw * 0.25f, bmax.z + hw * 0.25f);
            }
            const float uvs[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};

            const uint32_t base = nv;
            for (int k = 0; k < 4; ++k) {
                outVerts[nv * 3 + 0] = corners[k].x;
                outVerts[nv * 3 + 1] = corners[k].y;
                outVerts[nv * 3 + 2] = corners[k].z;
                // Smooth crown-envelope normal so volumetric shading looks soft from 150-450 m
                Vec3 vn = norm3(outN * 0.7f + norm3(corners[k] - mean) * 0.3f);
                outNorms[nv * 3 + 0] = vn.x;
                outNorms[nv * 3 + 1] = vn.y;
                outNorms[nv * 3 + 2] = vn.z;
                outUVs[nv * 2 + 0] = uvs[k][0];
                outUVs[nv * 2 + 1] = uvs[k][1];
                ++nv;
            }
            outTris[nt * 3 + 0] = base + 0; outTris[nt * 3 + 1] = base + 1; outTris[nt * 3 + 2] = base + 2; ++nt;
            outTris[nt * 3 + 0] = base + 0; outTris[nt * 3 + 1] = base + 2; outTris[nt * 3 + 2] = base + 3; ++nt;
        }
    }
    *outNVerts = nv;
    *outNTris = nt;
    return 0;
}

// Compute baked radial/vertical canopy AO [0..255] and wind sway weight [0..255]
void f3d_compute_ao_wind(const float* verts, uint32_t nVerts,
                         const float aabbMin[3], const float aabbMax[3],
                         uint8_t isLyingLog, uint8_t isFoliage,
                         uint8_t* outAO, uint8_t* outWind) {
    const float yMin = aabbMin[1];
    const float ySpan = std::max(0.05f, aabbMax[1] - aabbMin[1]);
    const float cx = 0.5f * (aabbMin[0] + aabbMax[0]);
    const float cy = yMin + 0.62f * ySpan;
    const float cz = 0.5f * (aabbMin[2] + aabbMax[2]);
    const float rx = std::max(0.05f, 0.5f * (aabbMax[0] - aabbMin[0]));
    const float ry = std::max(0.05f, 0.45f * ySpan);
    const float rz = std::max(0.05f, 0.5f * (aabbMax[2] - aabbMin[2]));

    for (uint32_t i = 0; i < nVerts; ++i) {
        const float px = verts[i * 3 + 0];
        const float py = verts[i * 3 + 1];
        const float pz = verts[i * 3 + 2];
        const float hFrac = std::clamp((py - yMin) / ySpan, 0.0f, 1.0f);

        if (isLyingLog) {
            // Lying logs darken near ground contact (y=0) and don't sway in wind
            const float ao = std::clamp(0.45f + 0.55f * hFrac, 0.0f, 1.0f);
            outAO[i] = static_cast<uint8_t>(std::lround(ao * 255.0f));
            outWind[i] = 0;
        } else {
            const float dx = (px - cx) / rx;
            const float dy = (py - cy) / ry;
            const float dz = (pz - cz) / rz;
            const float ellipR = std::sqrt(dx * dx + dy * dy * 0.65f + dz * dz);
            const float radialAO = std::clamp(0.32f + 0.68f * std::min(ellipR, 1.0f), 0.0f, 1.0f);
            const float skyAO = std::clamp(0.45f + 0.55f * hFrac, 0.0f, 1.0f);
            const float ao = isFoliage ? (0.65f * radialAO + 0.35f * skyAO)
                                       : (0.40f * radialAO + 0.60f * skyAO);
            outAO[i] = static_cast<uint8_t>(std::lround(std::clamp(ao, 0.0f, 1.0f) * 255.0f));

            const float hBend = std::max(0.0f, (hFrac - 0.08f) / 0.92f);
            const float rHoriz = std::sqrt(dx * dx + dz * dz);
            // Synchronized wood & foliage wind weight so leaves stay rigidly attached to twigs
            float wind = hBend * hBend * (0.45f + 0.55f * std::min(rHoriz, 1.0f));
            outWind[i] = static_cast<uint8_t>(std::lround(std::clamp(wind, 0.0f, 1.0f) * 255.0f));
        }
    }
}

// Initialize headless EGL OpenGL 4.5 context
int f3d_gpu_init() {
    if (g_gpu.initialized) return 0;

    auto queryDevices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    auto getPlatformDisplay = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));

    EGLDeviceEXT devices[8];
    EGLint numDev = 0;
    if (queryDevices && getPlatformDisplay && queryDevices(8, devices, &numDev) && numDev > 0) {
        for (EGLint i = 0; i < numDev; ++i) {
            EGLDisplay dpy = getPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
            if (dpy == EGL_NO_DISPLAY) continue;
            EGLint maj = 0, min = 0;
            if (!eglInitialize(dpy, &maj, &min)) continue;
            if (!eglBindAPI(EGL_OPENGL_API)) { eglTerminate(dpy); continue; }
            const EGLint cfgAttribs[] = {
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                EGL_NONE
            };
            EGLConfig cfg = nullptr;
            EGLint ncfg = 0;
            if (!eglChooseConfig(dpy, cfgAttribs, &cfg, 1, &ncfg) || ncfg < 1) {
                eglTerminate(dpy);
                continue;
            }
            const EGLint ctxAttribs[] = {
                EGL_CONTEXT_MAJOR_VERSION, 4,
                EGL_CONTEXT_MINOR_VERSION, 5,
                EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                EGL_NONE
            };
            EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttribs);
            if (ctx == EGL_NO_CONTEXT) { eglTerminate(dpy); continue; }
            if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
                eglDestroyContext(dpy, ctx);
                eglTerminate(dpy);
                continue;
            }
            g_gpu.dpy = dpy;
            g_gpu.ctx = ctx;
            break;
        }
    }
    if (g_gpu.ctx == EGL_NO_CONTEXT) {
        std::fprintf(stderr, "[bake_native] Failed to initialize headless EGL OpenGL 4.5 context\n");
        return -1;
    }

    g_gpu.prog = linkProgram(kImpostorVS, kImpostorFS);
    g_gpu.previewProg = linkProgram(kImpostorVS, kPreviewFS);
    if (!g_gpu.prog || !g_gpu.previewProg) return -2;

    glGenVertexArrays(1, &g_gpu.vao);
    glGenBuffers(1, &g_gpu.vbo);
    glGenBuffers(1, &g_gpu.ebo);
    glBindVertexArray(g_gpu.vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_gpu.vbo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_gpu.ebo);
    // Interleaved float vertex: pos(3) + norm(3) + uv(2) + ao(1) = 9 floats = 36 bytes
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 36, reinterpret_cast<void*>(0));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 36, reinterpret_cast<void*>(12));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 36, reinterpret_cast<void*>(24));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, 36, reinterpret_cast<void*>(32));

    // Fallback 1x1 white texture
    glGenTextures(1, &g_gpu.whiteTex);
    glBindTexture(GL_TEXTURE_2D, g_gpu.whiteTex);
    const uint8_t white[4] = {255, 255, 255, 255};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    g_gpu.initialized = true;
    return 0;
}

void f3d_gpu_shutdown() {
    if (!g_gpu.initialized) return;
    glDeleteTextures(1, &g_gpu.whiteTex);
    glDeleteBuffers(1, &g_gpu.ebo);
    glDeleteBuffers(1, &g_gpu.vbo);
    glDeleteVertexArrays(1, &g_gpu.vao);
    glDeleteProgram(g_gpu.prog);
    glDeleteProgram(g_gpu.previewProg);
    eglMakeCurrent(g_gpu.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(g_gpu.dpy, g_gpu.ctx);
    eglTerminate(g_gpu.dpy);
    g_gpu = GPUContext{};
}

// Upload an RGBA8 image into an OpenGL texture with alpha-coverage-preserving mipmaps
uint32_t f3d_gpu_upload_rgba_tex(const uint8_t* rgba, int w, int h, uint8_t isSrgb, uint8_t repeatWrap,
                                 uint8_t isAlphaCutout, float alphaCutoff) {
    if (!g_gpu.initialized) return 0;
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    std::vector<uint8_t> cur(rgba, rgba + w * h * 4);
    if (isAlphaCutout) {
        dilateSingleImageRGBA(cur.data(), w, h, 6, repeatWrap != 0);
    }
    const float baseCov = isAlphaCutout ? calcAlphaCoverage(cur.data(), w, h, alphaCutoff) : 0.0f;
    const GLenum intFmt = isSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;

    int mw = w, mh = h, level = 0;
    while (true) {
        glTexImage2D(GL_TEXTURE_2D, level, intFmt, mw, mh, 0, GL_RGBA, GL_UNSIGNED_BYTE, cur.data());
        if (mw == 1 && mh == 1) break;
        const int nw = std::max(1, mw >> 1);
        const int nh = std::max(1, mh >> 1);
        std::vector<uint8_t> next(nw * nh * 4);
        downsample2xRGBA(cur.data(), mw, mh, next.data(), nw, nh,
                         isAlphaCutout != 0, baseCov, alphaCutoff);
        cur.swap(next);
        mw = nw;
        mh = nh;
        ++level;
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, level);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, repeatWrap ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, repeatWrap ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    return tex;
}

void f3d_gpu_delete_tex(uint32_t tex) {
    if (g_gpu.initialized && tex != 0) {
        GLuint t = tex;
        glDeleteTextures(1, &t);
    }
}

struct BakerSubmeshInput {
    const float*    verts;       // 3 * nVerts
    const float*    norms;       // 3 * nVerts
    const float*    uvs;         // 2 * nVerts
    const uint8_t*  ao;          // nVerts (0..255)
    const uint32_t* tris;        // 3 * nTris
    uint32_t        nVerts;
    uint32_t        nTris;
    uint32_t        glTex;       // 0 -> whiteTex
    float           baseColor[4];
    float           alphaCutoff;
    uint8_t         isFoliage;
    uint8_t         pad[3];
};

// Bake 8x8 hemisphere octahedral impostor atlas (4x MSAA) -> outAlbedoRGBA & outNormalDepthRGBA
int f3d_gpu_bake_impostor(const BakerSubmeshInput* submeshes, int nSubmeshes,
                          const float sphereCenter[3], float sphereRadius,
                          int atlasSize, int gridSize,
                          uint8_t* outAlbedoRGBA, uint8_t* outNormalDepthRGBA) {
    if (!g_gpu.initialized || nSubmeshes <= 0 || atlasSize <= 0 || gridSize <= 1) return -1;

    // Upload all submesh geometry once into VBO/EBO
    struct DrawRange {
        uint32_t indexOffset;
        uint32_t indexCount;
        uint32_t glTex;
        float baseColor[4];
        float alphaCutoff;
        float isFoliage;
    };
    std::vector<float> vbuf;
    std::vector<uint32_t> ibuf;
    std::vector<DrawRange> ranges;
    ranges.reserve(nSubmeshes);

    uint32_t baseVertex = 0;
    for (int s = 0; s < nSubmeshes; ++s) {
        const auto& sm = submeshes[s];
        if (sm.nVerts == 0 || sm.nTris == 0) continue;
        const size_t oldV = vbuf.size();
        vbuf.resize(oldV + sm.nVerts * 9);
        for (uint32_t i = 0; i < sm.nVerts; ++i) {
            float* dst = &vbuf[oldV + i * 9];
            dst[0] = sm.verts[i * 3 + 0];
            dst[1] = sm.verts[i * 3 + 1];
            dst[2] = sm.verts[i * 3 + 2];
            dst[3] = sm.norms[i * 3 + 0];
            dst[4] = sm.norms[i * 3 + 1];
            dst[5] = sm.norms[i * 3 + 2];
            dst[6] = sm.uvs[i * 2 + 0];
            dst[7] = sm.uvs[i * 2 + 1];
            dst[8] = sm.ao ? (sm.ao[i] / 255.0f) : 1.0f;
        }
        DrawRange dr{};
        dr.indexOffset = static_cast<uint32_t>(ibuf.size());
        dr.indexCount = sm.nTris * 3;
        dr.glTex = sm.glTex ? sm.glTex : g_gpu.whiteTex;
        std::memcpy(dr.baseColor, sm.baseColor, sizeof(dr.baseColor));
        dr.alphaCutoff = sm.alphaCutoff;
        dr.isFoliage = sm.isFoliage ? 1.0f : 0.0f;

        ibuf.reserve(ibuf.size() + sm.nTris * 3);
        for (uint32_t i = 0; i < sm.nTris * 3; ++i) {
            ibuf.push_back(baseVertex + sm.tris[i]);
        }
        baseVertex += sm.nVerts;
        ranges.push_back(dr);
    }
    if (ranges.empty()) {
        std::memset(outAlbedoRGBA, 0, atlasSize * atlasSize * 4);
        std::memset(outNormalDepthRGBA, 0, atlasSize * atlasSize * 4);
        return 0;
    }

    glBindVertexArray(g_gpu.vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_gpu.vbo);
    glBufferData(GL_ARRAY_BUFFER, vbuf.size() * sizeof(float), vbuf.data(), GL_STREAM_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_gpu.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, ibuf.size() * sizeof(uint32_t), ibuf.data(), GL_STREAM_DRAW);

    // Render each tile at 2x supersampling with 4x MSAA (= 16 samples/texel!)
    // so fine 5cm conifer needle cards never drop out between pixel centers.
    const int tileSize = atlasSize / gridSize;
    const int ssTile = tileSize * 2;
    const GLsizei samples = 4;
    GLuint msaaFbo = 0, rboCol0 = 0, rboCol1 = 0, rboDepth = 0;
    glGenFramebuffers(1, &msaaFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);

    glGenRenderbuffers(1, &rboCol0);
    glBindRenderbuffer(GL_RENDERBUFFER, rboCol0);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_SRGB8_ALPHA8, ssTile, ssTile);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rboCol0);

    glGenRenderbuffers(1, &rboCol1);
    glBindRenderbuffer(GL_RENDERBUFFER, rboCol1);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, ssTile, ssTile);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_RENDERBUFFER, rboCol1);

    glGenRenderbuffers(1, &rboDepth);
    glBindRenderbuffer(GL_RENDERBUFFER, rboDepth);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, ssTile, ssTile);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rboDepth);

    const GLenum drawBufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, drawBufs);

    GLuint resFbo0 = 0, resTex0 = 0, resFbo1 = 0, resTex1 = 0;
    glGenFramebuffers(1, &resFbo0);
    glGenTextures(1, &resTex0);
    glBindTexture(GL_TEXTURE_2D, resTex0);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, ssTile, ssTile, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, resFbo0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resTex0, 0);

    glGenFramebuffers(1, &resFbo1);
    glGenTextures(1, &resTex1);
    glBindTexture(GL_TEXTURE_2D, resTex1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, ssTile, ssTile, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, resFbo1);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resTex1, 0);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);

    glUseProgram(g_gpu.prog);
    const GLint locVP = glGetUniformLocation(g_gpu.prog, "uViewProj");
    const GLint locSC = glGetUniformLocation(g_gpu.prog, "uSphereCenter");
    const GLint locSR = glGetUniformLocation(g_gpu.prog, "uSphereRadius");
    const GLint locTex = glGetUniformLocation(g_gpu.prog, "uAlbedoTex");
    const GLint locCol = glGetUniformLocation(g_gpu.prog, "uBaseColor");
    const GLint locCut = glGetUniformLocation(g_gpu.prog, "uAlphaCutoff");
    const GLint locFol = glGetUniformLocation(g_gpu.prog, "uIsFoliage");
    const GLint locClump = glGetUniformLocation(g_gpu.prog, "uSliceClumpShade");

    glUniform3fv(locSC, 1, sphereCenter);
    glUniform1f(locSR, sphereRadius);
    glUniform1i(locTex, 0);
    glUniform1f(locClump, 0.0f);
    glActiveTexture(GL_TEXTURE0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    const float clear0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float clear1[4] = {0.5f, 1.0f, 0.5f, 1.0f};
    const float clearD = 1.0f;
    const Vec3 center{sphereCenter[0], sphereCenter[1], sphereCenter[2]};

    std::vector<uint8_t> ssAlb(ssTile * ssTile * 4);
    std::vector<uint8_t> ssNrm(ssTile * ssTile * 4);

    for (int iy = 0; iy < gridSize; ++iy) {
        for (int ix = 0; ix < gridSize; ++ix) {
            const float s = static_cast<float>(ix) / static_cast<float>(gridSize - 1);
            const float t = static_cast<float>(iy) / static_cast<float>(gridSize - 1);
            float dx, dy, dz;
            forest3d::hemiOctahedralGridToDir(s, t, dx, dy, dz);
            const Vec3 viewDir{dx, dy, dz};
            const Vec3 eye = center + viewDir * (sphereRadius * 2.0f);
            const Vec3 upHint = (dy > 0.995f) ? Vec3{0.0f, 0.0f, -1.0f} : Vec3{0.0f, 1.0f, 0.0f};
            float vp[16];
            makeOrthoLookAt(eye, center, upHint, sphereRadius, vp);

            glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);
            glEnable(GL_FRAMEBUFFER_SRGB);
            glViewport(0, 0, ssTile, ssTile);
            glClearBufferfv(GL_COLOR, 0, clear0);
            glClearBufferfv(GL_COLOR, 1, clear1);
            glClearBufferfv(GL_DEPTH, 0, &clearD);

            glUseProgram(g_gpu.prog);
            glUniformMatrix4fv(locVP, 1, GL_FALSE, vp);

            for (const auto& dr : ranges) {
                glBindTexture(GL_TEXTURE_2D, dr.glTex);
                glUniform4fv(locCol, 1, dr.baseColor);
                glUniform1f(locCut, (dr.isFoliage > 0.5f) ? (dr.alphaCutoff * 0.52f) : dr.alphaCutoff);
                glUniform1f(locFol, dr.isFoliage);
                glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(dr.indexCount), GL_UNSIGNED_INT,
                               reinterpret_cast<void*>(static_cast<uintptr_t>(dr.indexOffset) * sizeof(uint32_t)));
            }
            glDisable(GL_FRAMEBUFFER_SRGB);

            // Resolve 2x supersampled tile
            glBindFramebuffer(GL_READ_FRAMEBUFFER, msaaFbo);
            glReadBuffer(GL_COLOR_ATTACHMENT0);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resFbo0);
            glDrawBuffer(GL_COLOR_ATTACHMENT0);
            glBlitFramebuffer(0, 0, ssTile, ssTile, 0, 0, ssTile, ssTile, GL_COLOR_BUFFER_BIT, GL_NEAREST);

            glBindFramebuffer(GL_READ_FRAMEBUFFER, msaaFbo);
            glReadBuffer(GL_COLOR_ATTACHMENT1);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resFbo1);
            glDrawBuffer(GL_COLOR_ATTACHMENT0);
            glBlitFramebuffer(0, 0, ssTile, ssTile, 0, 0, ssTile, ssTile, GL_COLOR_BUFFER_BIT, GL_NEAREST);

            glBindFramebuffer(GL_READ_FRAMEBUFFER, resFbo0);
            glReadPixels(0, 0, ssTile, ssTile, GL_RGBA, GL_UNSIGNED_BYTE, ssAlb.data());
            glBindFramebuffer(GL_READ_FRAMEBUFFER, resFbo1);
            glReadPixels(0, 0, ssTile, ssTile, GL_RGBA, GL_UNSIGNED_BYTE, ssNrm.data());

            // Alpha-weighted 2x2 downsample into atlas cell (preserves fine conifer needle silhouettes!)
            // Un-premultiply 4x MSAA resolve on GL_SRGB8_ALPHA8 in linear space before averaging so
            // partial-coverage conifer needles do not darken/shift hue into olive-grey.
            auto srgbToLin = [](float c) -> float {
                return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
            };
            auto linToSrgb = [](float c) -> float {
                c = std::clamp(c, 0.0f, 1.0f);
                return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
            };
            const int ox = ix * tileSize;
            const int oy = iy * tileSize;
            for (int y = 0; y < tileSize; ++y) {
                for (int x = 0; x < tileSize; ++x) {
                    float srLin = 0, sgLin = 0, sbLin = 0, snx = 0, sny = 0, snz = 0, wSum = 0;
                    float maxA = 0.0f, sumA = 0.0f, minD = 255.0f;
                    for (int dy2 = 0; dy2 < 2; ++dy2) {
                        for (int dx2 = 0; dx2 < 2; ++dx2) {
                            const int si = ((y * 2 + dy2) * ssTile + (x * 2 + dx2)) * 4;
                            const float a = ssAlb[si + 3] / 255.0f;
                            sumA += a;
                            if (a > maxA) maxA = a;
                            if (a > 0.05f) {
                                const float rLin = std::min(1.0f, srgbToLin(ssAlb[si + 0] / 255.0f) / a);
                                const float gLin = std::min(1.0f, srgbToLin(ssAlb[si + 1] / 255.0f) / a);
                                const float bLin = std::min(1.0f, srgbToLin(ssAlb[si + 2] / 255.0f) / a);
                                srLin += rLin * a;
                                sgLin += gLin * a;
                                sbLin += bLin * a;
                                snx += ssNrm[si + 0] * a;
                                sny += ssNrm[si + 1] * a;
                                snz += ssNrm[si + 2] * a;
                                minD = std::min(minD, static_cast<float>(ssNrm[si + 3]));
                                wSum += a;
                            }
                        }
                    }
                    const int di = ((oy + y) * atlasSize + (ox + x)) * 4;
                    if (wSum > 0.05f) {
                        outAlbedoRGBA[di + 0] = static_cast<uint8_t>(std::clamp(std::lround(linToSrgb(srLin / wSum) * 255.0f), 0L, 255L));
                        outAlbedoRGBA[di + 1] = static_cast<uint8_t>(std::clamp(std::lround(linToSrgb(sgLin / wSum) * 255.0f), 0L, 255L));
                        outAlbedoRGBA[di + 2] = static_cast<uint8_t>(std::clamp(std::lround(linToSrgb(sbLin / wSum) * 255.0f), 0L, 255L));
                        // Boost partial sub-pixel coverage slightly so thin conifers don't vanish
                        const float cov = std::min(1.0f, sumA * 0.35f + maxA * 0.40f);
                        outAlbedoRGBA[di + 3] = static_cast<uint8_t>(std::clamp(cov * 255.0f, 0.0f, 255.0f));
                        outNormalDepthRGBA[di + 0] = static_cast<uint8_t>(std::clamp(snx / wSum, 0.0f, 255.0f));
                        outNormalDepthRGBA[di + 1] = static_cast<uint8_t>(std::clamp(sny / wSum, 0.0f, 255.0f));
                        outNormalDepthRGBA[di + 2] = static_cast<uint8_t>(std::clamp(snz / wSum, 0.0f, 255.0f));
                        outNormalDepthRGBA[di + 3] = static_cast<uint8_t>(std::clamp(minD, 0.0f, 255.0f));
                    } else {
                        outAlbedoRGBA[di + 0] = 0; outAlbedoRGBA[di + 1] = 0;
                        outAlbedoRGBA[di + 2] = 0; outAlbedoRGBA[di + 3] = 0;
                        outNormalDepthRGBA[di + 0] = 128; outNormalDepthRGBA[di + 1] = 255;
                        outNormalDepthRGBA[di + 2] = 128; outNormalDepthRGBA[di + 3] = 255;
                    }
                }
            }
        }
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteTextures(1, &resTex0);
    glDeleteTextures(1, &resTex1);
    glDeleteFramebuffers(1, &resFbo0);
    glDeleteFramebuffers(1, &resFbo1);
    glDeleteRenderbuffers(1, &rboCol0);
    glDeleteRenderbuffers(1, &rboCol1);
    glDeleteRenderbuffers(1, &rboDepth);
    glDeleteFramebuffers(1, &msaaFbo);

    // Dilate RGB + Normal into transparent margin pixels strictly within each tile
    dilateTilesRGBA(outAlbedoRGBA, outNormalDepthRGBA, atlasSize, atlasSize, gridSize, 8);
    return 0;
}

// Bake a 512x512 6-slice 3D crown billboard cloud atlas for LOD 2:
//   Row 0 (y=0..255):   4 vertical axial slices (128x256 each) at 0, 45, 90, 135 deg
//   Row 1 (y=256..511): 2 crossed tilted crown-volume slices (256x256 each) at 34 deg tilt, phi=22.5/112.5 deg
int f3d_gpu_bake_crown_slices(const BakerSubmeshInput* submeshes, int nSubmeshes,
                              const float crownMin[3], const float crownMax[3],
                              uint8_t* outAtlas512RGBA) {
    if (!g_gpu.initialized || nSubmeshes <= 0 || !outAtlas512RGBA) return -1;

    struct DrawRange {
        uint32_t indexOffset;
        uint32_t indexCount;
        uint32_t glTex;
        float baseColor[4];
        float alphaCutoff;
        float isFoliage;
    };
    std::vector<float> vbuf;
    std::vector<uint32_t> ibuf;
    std::vector<DrawRange> ranges;
    ranges.reserve(nSubmeshes);

    uint32_t baseVertex = 0;
    for (int s = 0; s < nSubmeshes; ++s) {
        const auto& sm = submeshes[s];
        if (sm.nVerts == 0 || sm.nTris == 0) continue;
        const size_t oldV = vbuf.size();
        vbuf.resize(oldV + sm.nVerts * 9);
        for (uint32_t i = 0; i < sm.nVerts; ++i) {
            float* dst = &vbuf[oldV + i * 9];
            dst[0] = sm.verts[i * 3 + 0];
            dst[1] = sm.verts[i * 3 + 1];
            dst[2] = sm.verts[i * 3 + 2];
            dst[3] = sm.norms[i * 3 + 0];
            dst[4] = sm.norms[i * 3 + 1];
            dst[5] = sm.norms[i * 3 + 2];
            dst[6] = sm.uvs[i * 2 + 0];
            dst[7] = sm.uvs[i * 2 + 1];
            dst[8] = sm.ao ? (sm.ao[i] / 255.0f) : 1.0f;
        }
        DrawRange dr{};
        dr.indexOffset = static_cast<uint32_t>(ibuf.size());
        dr.indexCount = sm.nTris * 3;
        dr.glTex = sm.glTex ? sm.glTex : g_gpu.whiteTex;
        std::memcpy(dr.baseColor, sm.baseColor, sizeof(dr.baseColor));
        dr.alphaCutoff = sm.alphaCutoff;
        dr.isFoliage = sm.isFoliage ? 1.0f : 0.0f;

        ibuf.reserve(ibuf.size() + sm.nTris * 3);
        for (uint32_t i = 0; i < sm.nTris * 3; ++i) {
            ibuf.push_back(baseVertex + sm.tris[i]);
        }
        baseVertex += sm.nVerts;
        ranges.push_back(dr);
    }

    constexpr int kAtlas = 512;
    std::memset(outAtlas512RGBA, 0, static_cast<size_t>(kAtlas) * kAtlas * 4u);
    if (ranges.empty()) return 0;

    glBindVertexArray(g_gpu.vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_gpu.vbo);
    glBufferData(GL_ARRAY_BUFFER, vbuf.size() * sizeof(float), vbuf.data(), GL_STREAM_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_gpu.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, ibuf.size() * sizeof(uint32_t), ibuf.data(), GL_STREAM_DRAW);

    const float cx = 0.5f * (crownMin[0] + crownMax[0]);
    const float cy = 0.5f * (crownMin[1] + crownMax[1]);
    const float cz = 0.5f * (crownMin[2] + crownMax[2]);
    const float crownH = std::max(0.2f, crownMax[1] - crownMin[1]);
    const float halfW = std::max(0.1f, 0.5f * std::max(crownMax[0] - crownMin[0], crownMax[2] - crownMin[2])) * 1.03f;
    const float halfH = std::max(0.1f, 0.5f * crownH) * 1.03f;
    const float sphereCenter[3] = {cx, cy, cz};
    const float sphereRadius = std::sqrt(halfW * halfW + halfH * halfH);

    // Max supersampled tile is 512x512 (for 256x256 horizontal discs)
    constexpr int kMaxSS = 512;
    constexpr GLsizei samples = 4;
    GLuint msaaFbo = 0, rboCol0 = 0, rboCol1 = 0, rboDepth = 0;
    glGenFramebuffers(1, &msaaFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);

    glGenRenderbuffers(1, &rboCol0);
    glBindRenderbuffer(GL_RENDERBUFFER, rboCol0);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_SRGB8_ALPHA8, kMaxSS, kMaxSS);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rboCol0);

    glGenRenderbuffers(1, &rboCol1);
    glBindRenderbuffer(GL_RENDERBUFFER, rboCol1);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, kMaxSS, kMaxSS);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_RENDERBUFFER, rboCol1);

    glGenRenderbuffers(1, &rboDepth);
    glBindRenderbuffer(GL_RENDERBUFFER, rboDepth);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, kMaxSS, kMaxSS);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rboDepth);

    const GLenum drawBufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, drawBufs);

    GLuint resFbo0 = 0, resTex0 = 0;
    glGenFramebuffers(1, &resFbo0);
    glGenTextures(1, &resTex0);
    glBindTexture(GL_TEXTURE_2D, resTex0);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, kMaxSS, kMaxSS, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, resFbo0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resTex0, 0);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);

    glUseProgram(g_gpu.prog);
    const GLint locVP  = glGetUniformLocation(g_gpu.prog, "uViewProj");
    const GLint locSC  = glGetUniformLocation(g_gpu.prog, "uSphereCenter");
    const GLint locSR  = glGetUniformLocation(g_gpu.prog, "uSphereRadius");
    const GLint locTex = glGetUniformLocation(g_gpu.prog, "uAlbedoTex");
    const GLint locCol = glGetUniformLocation(g_gpu.prog, "uBaseColor");
    const GLint locCut  = glGetUniformLocation(g_gpu.prog, "uAlphaCutoff");
    const GLint locFol  = glGetUniformLocation(g_gpu.prog, "uIsFoliage");
    const GLint locClump = glGetUniformLocation(g_gpu.prog, "uSliceClumpShade");

    glUniform3fv(locSC, 1, sphereCenter);
    glUniform1f(locSR, sphereRadius);
    glUniform1i(locTex, 0);
    glUniform1f(locClump, 1.0f);
    glActiveTexture(GL_TEXTURE0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    const float clear0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float clear1[4] = {0.5f, 1.0f, 0.5f, 1.0f};
    const float clearD = 1.0f;

    auto srgbToLin = [](float c) -> float {
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    auto linToSrgb = [](float c) -> float {
        c = std::clamp(c, 0.0f, 1.0f);
        return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    };

    std::vector<uint8_t> ssAlb(static_cast<size_t>(kMaxSS) * kMaxSS * 4u);

    auto renderSlice = [&](int ox, int oy, int tw, int th,
                           const Vec3& center, const Vec3& right, const Vec3& up, const Vec3& fwd,
                           float hw, float hh, float hd) {
        const int ssW = tw * 2;
        const int ssH = th * 2;
        float vp[16];
        makeOrthoBox(center, right, up, fwd, hw, hh, hd, vp);

        glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);
        glEnable(GL_FRAMEBUFFER_SRGB);
        glViewport(0, 0, ssW, ssH);
        glClearBufferfv(GL_COLOR, 0, clear0);
        glClearBufferfv(GL_COLOR, 1, clear1);
        glClearBufferfv(GL_DEPTH, 0, &clearD);

        glUseProgram(g_gpu.prog);
        glUniformMatrix4fv(locVP, 1, GL_FALSE, vp);
        for (const auto& dr : ranges) {
            glBindTexture(GL_TEXTURE_2D, dr.glTex);
            glUniform4fv(locCol, 1, dr.baseColor);
            glUniform1f(locCut, dr.alphaCutoff * 0.68f);
            glUniform1f(locFol, dr.isFoliage);
            glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(dr.indexCount), GL_UNSIGNED_INT,
                           reinterpret_cast<void*>(static_cast<uintptr_t>(dr.indexOffset) * sizeof(uint32_t)));
        }
        glDisable(GL_FRAMEBUFFER_SRGB);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, msaaFbo);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resFbo0);
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        glBlitFramebuffer(0, 0, ssW, ssH, 0, 0, ssW, ssH, GL_COLOR_BUFFER_BIT, GL_NEAREST);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, resFbo0);
        glReadPixels(0, 0, ssW, ssH, GL_RGBA, GL_UNSIGNED_BYTE, ssAlb.data());

        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                float srLin = 0, sgLin = 0, sbLin = 0, wSum = 0;
                float maxA = 0.0f, sumA = 0.0f;
                for (int dy2 = 0; dy2 < 2; ++dy2) {
                    for (int dx2 = 0; dx2 < 2; ++dx2) {
                        const size_t si = (static_cast<size_t>(y * 2 + dy2) * ssW + (x * 2 + dx2)) * 4u;
                        const float a = ssAlb[si + 3] / 255.0f;
                        sumA += a;
                        if (a > maxA) maxA = a;
                        if (a > 0.05f) {
                            const float rLin = std::min(1.0f, srgbToLin(ssAlb[si + 0] / 255.0f) / a);
                            const float gLin = std::min(1.0f, srgbToLin(ssAlb[si + 1] / 255.0f) / a);
                            const float bLin = std::min(1.0f, srgbToLin(ssAlb[si + 2] / 255.0f) / a);
                            srLin += rLin * a;
                            sgLin += gLin * a;
                            sbLin += bLin * a;
                            wSum += a;
                        }
                    }
                }
                const size_t di = (static_cast<size_t>(oy + y) * kAtlas + (ox + x)) * 4u;
                if (wSum > 0.05f) {
                    outAtlas512RGBA[di + 0] = static_cast<uint8_t>(std::clamp(std::lround(linToSrgb(srLin / wSum) * 255.0f), 0L, 255L));
                    outAtlas512RGBA[di + 1] = static_cast<uint8_t>(std::clamp(std::lround(linToSrgb(sgLin / wSum) * 255.0f), 0L, 255L));
                    outAtlas512RGBA[di + 2] = static_cast<uint8_t>(std::clamp(std::lround(linToSrgb(sbLin / wSum) * 255.0f), 0L, 255L));
                    const float cov = std::min(1.0f, sumA * 0.25f + maxA * 0.12f);
                    outAtlas512RGBA[di + 3] = static_cast<uint8_t>(std::clamp(cov * 255.0f, 0.0f, 255.0f));
                }
            }
        }
        dilateRectRGBA(outAtlas512RGBA, kAtlas, ox, oy, tw, th, 5);
    };

    // 4 vertical axial slices (0, 45, 90, 135 deg) -> y=0..255
    for (int i = 0; i < 4; ++i) {
        const float th = static_cast<float>(i) * 0.785398163f;
        const Vec3 r{std::cos(th), 0.0f, -std::sin(th)};
        const Vec3 u{0.0f, 1.0f, 0.0f};
        const Vec3 f{-std::sin(th), 0.0f, -std::cos(th)};
        renderSlice(i * 128, 0, 128, 256, {cx, cy, cz}, r, u, f, halfW, halfH, halfW * 1.25f);
    }

    // 2 crossed tilted crown-volume slices (34 deg from horizontal, full crown depth) -> y=256..511
    constexpr float kBeta = 34.0f * (3.14159265359f / 180.0f);
    const float cb = std::cos(kBeta);
    const float sb = std::sin(kBeta);
    const float tiltedHH = std::sqrt((halfW * cb) * (halfW * cb) + (halfH * sb) * (halfH * sb)) * 1.03f;
    const float phis[2] = {0.3926990817f, 1.9634954085f};  // 22.5 deg and 112.5 deg
    for (int k = 0; k < 2; ++k) {
        const float phi = phis[k];
        const Vec3 r{std::cos(phi), 0.0f, -std::sin(phi)};
        const Vec3 hPerp{std::sin(phi), 0.0f, std::cos(phi)};
        const Vec3 u{cb * hPerp.x, sb, cb * hPerp.z};
        // Downward fwd so upper sunlit foliage wins GL_LESS depth test (makeOrthoBox uses +fwdAxis)
        const Vec3 f{sb * hPerp.x, -cb, sb * hPerp.z};
        renderSlice(k * 256, 256, 256, 256, {cx, cy, cz}, r, u, f, halfW, tiltedHH, sphereRadius);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteTextures(1, &resTex0);
    glDeleteFramebuffers(1, &resFbo0);
    glDeleteRenderbuffers(1, &rboCol0);
    glDeleteRenderbuffers(1, &rboCol1);
    glDeleteRenderbuffers(1, &rboDepth);
    glDeleteFramebuffers(1, &msaaFbo);
    return 0;
}

// Render a lit 3D preview image of a prototype from an angled side view for visual QA
int f3d_gpu_render_preview(const BakerSubmeshInput* submeshes, int nSubmeshes,
                           const float sphereCenter[3], float sphereRadius,
                           float azimuthDeg, float elevDeg,
                           int width, int height, uint8_t* outRGB) {
    if (!g_gpu.initialized || nSubmeshes <= 0) return -1;

    std::vector<float> vbuf;
    std::vector<uint32_t> ibuf;
    struct DrawRange { uint32_t off, cnt, tex; float col[4]; float cut, fol; };
    std::vector<DrawRange> ranges;
    uint32_t baseVertex = 0;
    for (int s = 0; s < nSubmeshes; ++s) {
        const auto& sm = submeshes[s];
        if (sm.nVerts == 0 || sm.nTris == 0) continue;
        size_t oldV = vbuf.size();
        vbuf.resize(oldV + sm.nVerts * 9);
        for (uint32_t i = 0; i < sm.nVerts; ++i) {
            float* d = &vbuf[oldV + i * 9];
            d[0] = sm.verts[i * 3 + 0]; d[1] = sm.verts[i * 3 + 1]; d[2] = sm.verts[i * 3 + 2];
            d[3] = sm.norms[i * 3 + 0]; d[4] = sm.norms[i * 3 + 1]; d[5] = sm.norms[i * 3 + 2];
            d[6] = sm.uvs[i * 2 + 0];   d[7] = sm.uvs[i * 2 + 1];
            d[8] = sm.ao ? (sm.ao[i] / 255.0f) : 1.0f;
        }
        DrawRange dr{static_cast<uint32_t>(ibuf.size()), sm.nTris * 3, sm.glTex ? sm.glTex : g_gpu.whiteTex,
                     {sm.baseColor[0], sm.baseColor[1], sm.baseColor[2], sm.baseColor[3]},
                     sm.alphaCutoff, sm.isFoliage ? 1.0f : 0.0f};
        for (uint32_t i = 0; i < sm.nTris * 3; ++i) ibuf.push_back(baseVertex + sm.tris[i]);
        baseVertex += sm.nVerts;
        ranges.push_back(dr);
    }

    glBindVertexArray(g_gpu.vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_gpu.vbo);
    glBufferData(GL_ARRAY_BUFFER, vbuf.size() * sizeof(float), vbuf.data(), GL_STREAM_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_gpu.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, ibuf.size() * sizeof(uint32_t), ibuf.data(), GL_STREAM_DRAW);

    GLuint fbo = 0, rboC = 0, rboD = 0, resFbo = 0, resTex = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenRenderbuffers(1, &rboC);
    glBindRenderbuffer(GL_RENDERBUFFER, rboC);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_SRGB8_ALPHA8, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rboC);
    glGenRenderbuffers(1, &rboD);
    glBindRenderbuffer(GL_RENDERBUFFER, rboD);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_DEPTH_COMPONENT24, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rboD);

    glGenFramebuffers(1, &resFbo);
    glGenTextures(1, &resTex);
    glBindTexture(GL_TEXTURE_2D, resTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, resFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resTex, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glEnable(GL_FRAMEBUFFER_SRGB);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glViewport(0, 0, width, height);
    glClearColor(0.55f, 0.70f, 0.86f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const float az = azimuthDeg * 3.14159265f / 180.0f;
    const float el = elevDeg * 3.14159265f / 180.0f;
    const Vec3 dir{std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az)};
    const Vec3 center{sphereCenter[0], sphereCenter[1], sphereCenter[2]};
    float vp[16];
    makeOrthoLookAt(center + dir * (sphereRadius * 2.0f), center, Vec3{0.0f, 1.0f, 0.0f}, sphereRadius * 1.05f, vp);

    glUseProgram(g_gpu.previewProg);
    glUniformMatrix4fv(glGetUniformLocation(g_gpu.previewProg, "uViewProj"), 1, GL_FALSE, vp);
    glUniform3fv(glGetUniformLocation(g_gpu.previewProg, "uSphereCenter"), 1, sphereCenter);
    glUniform1f(glGetUniformLocation(g_gpu.previewProg, "uSphereRadius"), sphereRadius);
    Vec3 sun = norm3({0.6f, 0.75f, 0.5f});
    glUniform3f(glGetUniformLocation(g_gpu.previewProg, "uSunDir"), sun.x, sun.y, sun.z);
    glUniform1i(glGetUniformLocation(g_gpu.previewProg, "uAlbedoTex"), 0);
    glActiveTexture(GL_TEXTURE0);

    for (const auto& dr : ranges) {
        glBindTexture(GL_TEXTURE_2D, dr.tex);
        glUniform4fv(glGetUniformLocation(g_gpu.previewProg, "uBaseColor"), 1, dr.col);
        glUniform1f(glGetUniformLocation(g_gpu.previewProg, "uAlphaCutoff"), dr.cut);
        glUniform1f(glGetUniformLocation(g_gpu.previewProg, "uIsFoliage"), dr.fol);
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(dr.cnt), GL_UNSIGNED_INT,
                       reinterpret_cast<void*>(static_cast<uintptr_t>(dr.off) * sizeof(uint32_t)));
    }
    glDisable(GL_FRAMEBUFFER_SRGB);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resFbo);
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, resFbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, outRGB);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteTextures(1, &resTex);
    glDeleteFramebuffers(1, &resFbo);
    glDeleteRenderbuffers(1, &rboC);
    glDeleteRenderbuffers(1, &rboD);
    glDeleteFramebuffers(1, &fbo);
    return 0;
}

// Generate alpha-preserving mipmap chain down to 1x1 + compress all mips to BC7 on GPU.
// Uses OpenGL logical mip dimensions max(1, w>>m) x max(1, h>>m) so both square and
// non-square textures are 100% mipmap-complete when uploaded via glCompressedTexImage2D.
int f3d_gpu_compress_bc7_mipchain(const uint8_t* rgba, int width, int height,
                                  uint8_t isSrgb, uint8_t isAlphaCutout, float alphaCutoff,
                                  uint8_t dilateEdges,
                                  uint8_t* outBuf, uint32_t outBufCapacity,
                                  uint8_t* outMipCount, uint32_t* outTotalBytes) {
    if (!g_gpu.initialized || width < 1 || height < 1) return -1;

    std::vector<uint8_t> cur(rgba, rgba + width * height * 4);
    if (dilateEdges) {
        // dilateEdges: 1 = clamp-edge dilation, 2 = repeat-wrap dilation
        dilateSingleImageRGBA(cur.data(), width, height, 6, dilateEdges >= 2);
    }
    const float baseCov = isAlphaCutout ? calcAlphaCoverage(cur.data(), width, height, alphaCutoff) : 0.0f;

    const GLenum internalFmt = isSrgb ? GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM : GL_COMPRESSED_RGBA_BPTC_UNORM;
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    int mw = width, mh = height;
    uint32_t offset = 0;
    uint8_t mips = 0;

    while (true) {
        const uint32_t mipBytes = forest3d::calcMipByteSize(
            isSrgb ? forest3d::TexFormat::BC7_SRGB : forest3d::TexFormat::BC7_UNORM,
            static_cast<uint32_t>(mw), static_cast<uint32_t>(mh));
        if (offset + mipBytes > outBufCapacity) {
            glDeleteTextures(1, &tex);
            return -2;
        }
        glTexImage2D(GL_TEXTURE_2D, 0, internalFmt, mw, mh, 0, GL_RGBA, GL_UNSIGNED_BYTE, cur.data());
        GLint actualSz = 0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &actualSz);
        if (actualSz != static_cast<GLint>(mipBytes)) {
            glDeleteTextures(1, &tex);
            return -3;
        }
        glGetCompressedTexImage(GL_TEXTURE_2D, 0, outBuf + offset);
        offset += mipBytes;
        ++mips;

        if (mw == 1 && mh == 1) break;
        const int nw = std::max(1, mw >> 1);
        const int nh = std::max(1, mh >> 1);
        std::vector<uint8_t> next(nw * nh * 4);
        downsample2xRGBA(cur.data(), mw, mh, next.data(), nw, nh,
                         isAlphaCutout != 0, baseCov, alphaCutoff);
        cur.swap(next);
        mw = nw;
        mh = nh;
    }

    glDeleteTextures(1, &tex);
    *outMipCount = mips;
    *outTotalBytes = offset;
    return 0;
}

}  // extern "C"
