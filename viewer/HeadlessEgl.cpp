#include "HeadlessEgl.h"

#include <QImage>

#if defined(FOREST3D_HAS_EGL)
#  include <EGL/egl.h>
#  include <EGL/eglext.h>
#  define GL_GLEXT_PROTOTYPES
#  include <GL/gl.h>
#  include <GL/glext.h>
#endif

#include <algorithm>
#include <cstring>
#include <iostream>

namespace forest3d::viewer {

HeadlessEgl::~HeadlessEgl() { shutdown(); }

void* HeadlessEgl::getProcAddress(const char* name) {
#if defined(FOREST3D_HAS_EGL)
    return reinterpret_cast<void*>(eglGetProcAddress(name));
#else
    (void)name;
    return nullptr;
#endif
}

bool HeadlessEgl::init(int width, int height, std::string* outError) {
#if !defined(FOREST3D_HAS_EGL)
    (void)width; (void)height;
    if (outError) *outError = "Headless EGL not compiled on this platform";
    return false;
#else
    shutdown();
    m_width = std::max(width, 16);
    m_height = std::max(height, 16);

    EGLDisplay dpy = EGL_NO_DISPLAY;
    auto queryDevices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    auto getPlatDpy   = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));

    if (queryDevices && getPlatDpy) {
        EGLDeviceEXT devices[8];
        EGLint numDevices = 0;
        if (queryDevices(8, devices, &numDevices) && numDevices > 0) {
            for (EGLint i = 0; i < numDevices; ++i) {
                EGLDisplay candidate = getPlatDpy(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
                if (candidate != EGL_NO_DISPLAY) {
                    EGLint maj = 0, min = 0;
                    if (eglInitialize(candidate, &maj, &min)) {
                        dpy = candidate;
                        break;
                    }
                }
            }
        }
    }

    if (dpy == EGL_NO_DISPLAY && getPlatDpy) {
        dpy = getPlatDpy(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        if (dpy != EGL_NO_DISPLAY) {
            EGLint maj = 0, min = 0;
            if (!eglInitialize(dpy, &maj, &min)) dpy = EGL_NO_DISPLAY;
        }
    }

    if (dpy == EGL_NO_DISPLAY) {
        dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (dpy != EGL_NO_DISPLAY) {
            EGLint maj = 0, min = 0;
            if (!eglInitialize(dpy, &maj, &min)) dpy = EGL_NO_DISPLAY;
        }
    }

    if (dpy == EGL_NO_DISPLAY) {
        if (outError) *outError = "Failed to initialize EGL 1.5 display";
        return false;
    }

    if (!eglBindAPI(EGL_OPENGL_API)) {
        eglTerminate(dpy);
        if (outError) *outError = "eglBindAPI(EGL_OPENGL_API) failed";
        return false;
    }

    const EGLint cfgAttribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig cfg = nullptr;
    EGLint numCfg = 0;
    if (!eglChooseConfig(dpy, cfgAttribs, &cfg, 1, &numCfg) || numCfg < 1) {
        // Retry without surface-type constraint for pure surfaceless configs
        const EGLint cfgAttribs2[] = {
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_NONE
        };
        if (!eglChooseConfig(dpy, cfgAttribs2, &cfg, 1, &numCfg) || numCfg < 1) {
            eglTerminate(dpy);
            if (outError) *outError = "No OpenGL-capable EGLConfig found";
            return false;
        }
    }

    const EGLint ctxAttribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4,
        EGL_CONTEXT_MINOR_VERSION, 5,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE
    };
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttribs);
    if (ctx == EGL_NO_CONTEXT) {
        eglTerminate(dpy);
        if (outError) *outError = "Failed to create OpenGL 4.5 Core EGL context";
        return false;
    }

    if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        eglDestroyContext(dpy, ctx);
        eglTerminate(dpy);
        if (outError) *outError = "eglMakeCurrent (surfaceless) failed";
        return false;
    }

    m_display = dpy;
    m_context = ctx;

    // Create offscreen RGBA8 + Depth24 FBO
    glGenFramebuffers(1, &m_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);

    glGenTextures(1, &m_colorTex);
    glBindTexture(GL_TEXTURE_2D, m_colorTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, m_width, m_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorTex, 0);

    glGenRenderbuffers(1, &m_depthRbo);
    glBindRenderbuffer(GL_RENDERBUFFER, m_depthRbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, m_width, m_height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, m_depthRbo);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        shutdown();
        if (outError) *outError = "Headless EGL offscreen FBO incomplete";
        return false;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const auto* rendererStr = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const auto* versionStr  = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    std::cout << "[EGL] Renderer: " << (rendererStr ? rendererStr : "unknown")
              << " | GL: " << (versionStr ? versionStr : "unknown") << std::endl;
    return true;
#endif
}

void HeadlessEgl::shutdown() {
#if defined(FOREST3D_HAS_EGL)
    if (m_display && m_context) {
        if (m_fbo) { glDeleteFramebuffers(1, &m_fbo); m_fbo = 0; }
        if (m_colorTex) { glDeleteTextures(1, &m_colorTex); m_colorTex = 0; }
        if (m_depthRbo) { glDeleteRenderbuffers(1, &m_depthRbo); m_depthRbo = 0; }
        eglMakeCurrent(static_cast<EGLDisplay>(m_display), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(static_cast<EGLDisplay>(m_display), static_cast<EGLContext>(m_context));
        eglTerminate(static_cast<EGLDisplay>(m_display));
    }
    m_display = nullptr;
    m_context = nullptr;
#endif
}

void HeadlessEgl::readPixelsRgba(std::vector<uint8_t>& outBottomUp) const {
#if defined(FOREST3D_HAS_EGL)
    outBottomUp.resize(static_cast<size_t>(m_width) * static_cast<size_t>(m_height) * 4u);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, m_fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, m_width, m_height, GL_RGBA, GL_UNSIGNED_BYTE, outBottomUp.data());
#else
    outBottomUp.clear();
#endif
}

bool HeadlessEgl::savePng(const std::string& path, std::string* outError) const {
    std::vector<uint8_t> buf;
    readPixelsRgba(buf);
    if (buf.empty()) {
        if (outError) *outError = "Empty framebuffer readback";
        return false;
    }
    QImage img(buf.data(), m_width, m_height, m_width * 4, QImage::Format_RGBA8888);
#if QT_VERSION >= QT_VERSION_CHECK(6, 9, 0)
    QImage flipped = img.flipped(Qt::Vertical);
#else
    QImage flipped = img.mirrored(false, true);
#endif
    if (!flipped.save(QString::fromStdString(path), "PNG")) {
        if (outError) *outError = "Failed to save PNG: " + path;
        return false;
    }
    return true;
}

}  // namespace forest3d::viewer
