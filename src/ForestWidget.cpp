#include "forest3d/ForestWidget.h"
#include "forest3d/VideoRecorder.h"

#include <QKeyEvent>
#include <QMouseEvent>
#include <QOpenGLContext>
#include <QSurfaceFormat>
#include <QWheelEvent>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace forest3d {

namespace {

void* qtGetProcAddress(const char* name) {
    QOpenGLContext* ctx = QOpenGLContext::currentContext();
    if (!ctx) return nullptr;
    return reinterpret_cast<void*>(ctx->getProcAddress(name));
}

}  // namespace

ForestWidget::ForestWidget(QWidget* parent)
    : QOpenGLWidget(parent) {
    QSurfaceFormat fmt;
    fmt.setVersion(4, 5);
    fmt.setProfile(QSurfaceFormat::CoreProfile);
    fmt.setDepthBufferSize(24);
    fmt.setSwapInterval(1);
    setFormat(fmt);
    setFocusPolicy(Qt::StrongFocus);
    setMouseTracking(true);

    m_clock.start();
    m_lastTickNs = m_clock.nsecsElapsed();
    connect(&m_frameTimer, &QTimer::timeout, this, [this]() {
        const qint64 now = m_clock.nsecsElapsed();
        const float dt = std::clamp(static_cast<float>((now - m_lastTickNs) * 1e-9), 0.001f, 0.1f);
        m_lastTickNs = now;
        if (!m_keysDown.isEmpty()) {
            updateKeyboardCamera(dt);
        }
        update();
    });
    m_frameTimer.start(16);
}

ForestWidget::~ForestWidget() {
    if (m_recorder.isRecording()) m_recorder.finish();
    makeCurrent();
    m_renderer.shutdown();
    doneCurrent();
}

void ForestWidget::setAssetPackPath(const std::string& pakPath) {
    m_pakPath = pakPath;
    m_pakDirty = true;
    update();
}

void ForestWidget::setTerrainTextureDir(const std::string& dirPath) {
    m_terrainTexDir = dirPath;
    m_renderer.setTerrainTextureDir(dirPath);
    update();
}

void ForestWidget::setScene(std::shared_ptr<SceneData> scene) {
    m_pendingScene = std::move(scene);
    m_sceneDirty = true;
    if (m_pendingScene) {
        CameraState cam{};
        std::copy(std::begin(m_pendingScene->defaultCamera.pos), std::end(m_pendingScene->defaultCamera.pos), std::begin(cam.pos));
        std::copy(std::begin(m_pendingScene->defaultCamera.target), std::end(m_pendingScene->defaultCamera.target), std::begin(cam.target));
        cam.fovDeg = m_pendingScene->defaultCamera.fov_deg;
        setCameraState(cam);
    }
    update();
}

void ForestWidget::setCameraState(const CameraState& cam) {
    m_camera = cam;
    syncOrbitFromCamera();
    update();
}

void ForestWidget::setFovDeg(float fovDeg) {
    m_camera.fovDeg = std::clamp(fovDeg, 20.0f, 100.0f);
    update();
}

void ForestWidget::applyPresetCamera(const CameraKeyframe& preset) {
    CameraState cam = m_camera;
    std::copy(std::begin(preset.pos), std::end(preset.pos), std::begin(cam.pos));
    std::copy(std::begin(preset.target), std::end(preset.target), std::begin(cam.target));
    cam.fovDeg = preset.fov_deg;
    setCameraState(cam);
}

bool ForestWidget::saveViewportScreenshot(const std::string& pngPath) {
    const QImage img = grabFramebuffer();
    if (img.isNull()) return false;
    return img.save(QString::fromStdString(pngPath), "PNG");
}

bool ForestWidget::renderAndSaveHighQualityStill(const std::string& pngPath, int samples, std::string* outError) {
    const bool wasActive = m_frameTimer.isActive();
    if (wasActive) m_frameTimer.stop();
    makeCurrent();
    uploadPendingData();
    if (!m_renderer.isInitialized()) {
        doneCurrent();
        if (wasActive) m_frameTimer.start(16);
        if (outError) *outError = "Renderer is not initialized";
        return false;
    }
    const float dpr = static_cast<float>(devicePixelRatio());
    const int w = std::max(1, static_cast<int>(width() * dpr));
    const int h = std::max(1, static_cast<int>(height() * dpr));
    const float t = static_cast<float>(m_clock.elapsed() * 0.001);
    HighQualityStillOptions opts{};
    opts.samples = samples;
    const bool ok = m_renderer.saveHighQualityStillPng(m_camera, w, h, opts, pngPath, t, outError);
    doneCurrent();
    if (wasActive) m_frameTimer.start(16);
    update();
    return ok;
}

bool ForestWidget::startVideoRecording(const std::string& outputPath, int fps, std::string* outError) {
    const int w = static_cast<int>(width() * devicePixelRatio()) & ~1;
    const int h = static_cast<int>(height() * devicePixelRatio()) & ~1;
    return m_recorder.start(outputPath, w, h, fps, 18, outError);
}

void ForestWidget::stopVideoRecording() {
    if (m_recorder.isRecording()) m_recorder.finish();
}

bool ForestWidget::isRecording() const noexcept {
    return m_recorder.isRecording();
}

void ForestWidget::initializeGL() {
    std::string err;
    if (!m_renderer.initialize(&qtGetProcAddress, &err)) {
        emit rendererError(QString::fromStdString(err));
        return;
    }
    if (!m_terrainTexDir.empty()) {
        m_renderer.setTerrainTextureDir(m_terrainTexDir);
    }
    uploadPendingData();
}

void ForestWidget::resizeGL(int, int) {
    update();
}

void ForestWidget::uploadPendingData() {
    if (!m_renderer.isInitialized()) return;
    std::string err;
    if (m_pakDirty && !m_pakPath.empty()) {
        if (!m_renderer.loadAssetPack(m_pakPath, &err)) {
            emit rendererError(QString::fromStdString(err));
        }
        m_pakDirty = false;
    }
    if (m_sceneDirty && m_pendingScene) {
        if (!m_renderer.loadScene(*m_pendingScene, &err)) {
            emit rendererError(QString::fromStdString(err));
        }
        m_sceneDirty = false;
    }
}

void ForestWidget::paintGL() {
    uploadPendingData();
    if (!m_renderer.isInitialized()) return;

    const float dpr = static_cast<float>(devicePixelRatio());
    const int w = std::max(1, static_cast<int>(width() * dpr));
    const int h = std::max(1, static_cast<int>(height() * dpr));
    const float t = static_cast<float>(m_clock.elapsed() * 0.001);

    m_renderer.renderFrame(m_camera, w, h, t, defaultFramebufferObject(), false);

    if (m_recorder.isRecording()) {
        const int rw = w & ~1;
        const int rh = h & ~1;
        m_readbackBuf.resize(static_cast<size_t>(rw) * rh * 4u);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, rw, rh, GL_RGBA, GL_UNSIGNED_BYTE, m_readbackBuf.data());
        m_recorder.writeFrame(m_readbackBuf.data(), rw, rh);
    }
    emit frameRendered(m_renderer.lastStats());
}

void ForestWidget::syncOrbitFromCamera() {
    const glm::vec3 p(m_camera.pos[0], m_camera.pos[1], m_camera.pos[2]);
    const glm::vec3 t(m_camera.target[0], m_camera.target[1], m_camera.target[2]);
    const glm::vec3 d = p - t;
    m_orbitDist = std::max(glm::length(d), 2.0f);
    m_orbitPitchDeg = glm::degrees(std::asin(std::clamp(d.y / m_orbitDist, -0.99f, 0.99f)));
    m_orbitYawDeg = glm::degrees(std::atan2(d.x, d.z));

    const glm::vec3 fwd = glm::normalize(t - p);
    m_flyPitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
    m_flyYawDeg = glm::degrees(std::atan2(fwd.x, fwd.z));
}

void ForestWidget::updateCameraFromOrbit() {
    const float yaw = glm::radians(m_orbitYawDeg);
    const float pitch = glm::radians(std::clamp(m_orbitPitchDeg, -85.0f, 85.0f));
    const float cp = std::cos(pitch);
    const glm::vec3 offset(cp * std::sin(yaw) * m_orbitDist,
                           std::sin(pitch) * m_orbitDist,
                           cp * std::cos(yaw) * m_orbitDist);
    m_camera.pos[0] = m_camera.target[0] + offset.x;
    m_camera.pos[1] = m_camera.target[1] + offset.y;
    m_camera.pos[2] = m_camera.target[2] + offset.z;
}

void ForestWidget::updateKeyboardCamera(float dt) {
    const float boost = m_keysDown.contains(Qt::Key_Shift) ? 4.0f : 1.0f;
    const bool goUp = m_keysDown.contains(Qt::Key_PageUp) || m_keysDown.contains(Qt::Key_E);
    const bool goDown = m_keysDown.contains(Qt::Key_PageDown) || m_keysDown.contains(Qt::Key_Q);

    if (m_camMode == CameraMode::Orbit) {
        const float elevSpeed = std::max(20.0f, m_orbitDist * 0.45f) * boost;
        float dy = 0.0f;
        if (goUp) dy += elevSpeed * dt;
        if (goDown) dy -= elevSpeed * dt;
        if (dy != 0.0f) {
            m_camera.pos[1] += dy;
            m_camera.target[1] += dy;
        }
        return;
    }

    const float yaw = glm::radians(m_flyYawDeg);
    const float pitch = glm::radians(m_flyPitchDeg);
    const glm::vec3 fwd = glm::normalize(glm::vec3(std::cos(pitch) * std::sin(yaw),
                                                   std::sin(pitch),
                                                   std::cos(pitch) * std::cos(yaw)));
    const glm::vec3 right = glm::normalize(glm::cross(fwd, glm::vec3(0, 1, 0)));
    const float speed = m_moveSpeed * boost;

    glm::vec3 pos(m_camera.pos[0], m_camera.pos[1], m_camera.pos[2]);
    if (m_keysDown.contains(Qt::Key_W)) pos += fwd * (speed * dt);
    if (m_keysDown.contains(Qt::Key_S)) pos -= fwd * (speed * dt);
    if (m_keysDown.contains(Qt::Key_D)) pos += right * (speed * dt);
    if (m_keysDown.contains(Qt::Key_A)) pos -= right * (speed * dt);
    if (goUp) pos.y += speed * dt;
    if (goDown) pos.y -= speed * dt;

    m_camera.pos[0] = pos.x; m_camera.pos[1] = pos.y; m_camera.pos[2] = pos.z;
    const glm::vec3 tgt = pos + fwd * 50.0f;
    m_camera.target[0] = tgt.x; m_camera.target[1] = tgt.y; m_camera.target[2] = tgt.z;
}

void ForestWidget::mousePressEvent(QMouseEvent* event) {
    m_lastMousePos = event->pos();
    m_mouseButtons = event->buttons();
}

void ForestWidget::mouseMoveEvent(QMouseEvent* event) {
    if (m_mouseButtons == Qt::NoButton) return;
    const QPoint delta = event->pos() - m_lastMousePos;
    m_lastMousePos = event->pos();

    if (m_camMode == CameraMode::Orbit) {
        if (m_mouseButtons & Qt::LeftButton) {
            m_orbitYawDeg -= delta.x() * 0.35f;
            m_orbitPitchDeg = std::clamp(m_orbitPitchDeg + delta.y() * 0.35f, -15.0f, 85.0f);
            updateCameraFromOrbit();
        } else if (m_mouseButtons & Qt::RightButton) {
            const float panScale = m_orbitDist * 0.0018f;
            const glm::vec3 fwd = glm::normalize(glm::vec3(m_camera.target[0] - m_camera.pos[0], 0.0f, m_camera.target[2] - m_camera.pos[2]));
            const glm::vec3 right = glm::normalize(glm::cross(fwd, glm::vec3(0, 1, 0)));
            m_camera.target[0] -= right.x * delta.x() * panScale;
            m_camera.target[2] -= right.z * delta.x() * panScale;
            m_camera.target[0] += fwd.x * delta.y() * panScale;
            m_camera.target[2] += fwd.z * delta.y() * panScale;
            updateCameraFromOrbit();
        }
    } else if (m_mouseButtons & Qt::LeftButton) {
        m_flyYawDeg -= delta.x() * 0.25f;
        m_flyPitchDeg = std::clamp(m_flyPitchDeg - delta.y() * 0.25f, -85.0f, 85.0f);
        updateKeyboardCamera(0.0f);
    }
    update();
}

void ForestWidget::mouseReleaseEvent(QMouseEvent* event) {
    m_mouseButtons = event->buttons();
}

void ForestWidget::wheelEvent(QWheelEvent* event) {
    const float steps = event->angleDelta().y() / 120.0f;
    if (m_camMode == CameraMode::Orbit) {
        m_orbitDist = std::clamp(m_orbitDist * std::pow(0.86f, steps), 4.0f, 12000.0f);
        updateCameraFromOrbit();
    } else {
        m_moveSpeed = std::clamp(m_moveSpeed * std::pow(1.2f, steps), 5.0f, 800.0f);
    }
    update();
}

void ForestWidget::keyPressEvent(QKeyEvent* event) {
    const int k = event->key();
    const bool isNav = (k == Qt::Key_W || k == Qt::Key_A || k == Qt::Key_S || k == Qt::Key_D ||
                        k == Qt::Key_Q || k == Qt::Key_E || k == Qt::Key_PageUp || k == Qt::Key_PageDown);
    if (!event->isAutoRepeat()) m_keysDown.insert(k);
    if (isNav) event->accept();
    else QOpenGLWidget::keyPressEvent(event);
}

void ForestWidget::keyReleaseEvent(QKeyEvent* event) {
    if (!event->isAutoRepeat()) m_keysDown.remove(event->key());
    QOpenGLWidget::keyReleaseEvent(event);
}

}  // namespace forest3d
