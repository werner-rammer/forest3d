#pragma once

// =============================================================================
// forest3d-viewer — Direct EGL 1.5 Surfaceless OpenGL 4.5 Context
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

namespace forest3d::viewer {

class HeadlessEgl {
public:
    HeadlessEgl() = default;
    ~HeadlessEgl();

    HeadlessEgl(const HeadlessEgl&) = delete;
    HeadlessEgl& operator=(const HeadlessEgl&) = delete;

    bool init(int width, int height, std::string* outError = nullptr);
    void shutdown();

    static void* getProcAddress(const char* name);

    uint32_t fbo() const noexcept { return m_fbo; }
    int width() const noexcept { return m_width; }
    int height() const noexcept { return m_height; }

    void readPixelsRgba(std::vector<uint8_t>& outBottomUp) const;
    bool savePng(const std::string& path, std::string* outError = nullptr) const;

private:
    void*    m_display = nullptr;
    void*    m_context = nullptr;
    uint32_t m_fbo = 0;
    uint32_t m_colorTex = 0;
    uint32_t m_depthRbo = 0;
    int      m_width = 0;
    int      m_height = 0;
};

}  // namespace forest3d::viewer
