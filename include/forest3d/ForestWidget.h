#pragma once

// =============================================================================
// forest3d — Drop-In Qt6 OpenGL 4.5 Viewport Widget (iLand & EcoViz)
// =============================================================================

#include "forest3d/ForestRenderer.h"
#include "forest3d/VideoRecorder.h"

#include <QElapsedTimer>
#include <QOpenGLWidget>
#include <QPoint>
#include <QSet>
#include <QTimer>

#include <memory>
#include <string>

namespace forest3d {

class ForestWidget : public QOpenGLWidget {
    Q_OBJECT
public:
    enum class CameraMode {
        Orbit,
        Flyover,
    };

    explicit ForestWidget(QWidget* parent = nullptr);
    ~ForestWidget() override;

    // Configure asset pack & terrain texture directory (can be called before or after GL init).
    void setAssetPackPath(const std::string& pakPath);
    void setTerrainTextureDir(const std::string& dirPath);

    // Queue or immediately upload a SceneData bundle.
    void setScene(std::shared_ptr<SceneData> scene);

    ForestRenderer& renderer() noexcept { return m_renderer; }
    const ForestRenderer& renderer() const noexcept { return m_renderer; }

    void setCameraState(const CameraState& cam);
    CameraState cameraState() const noexcept { return m_camera; }
    void setFovDeg(float fovDeg);
    void applyPresetCamera(const CameraKeyframe& preset);
    void setCameraMode(CameraMode mode) noexcept { m_camMode = mode; }
    CameraMode cameraMode() const noexcept { return m_camMode; }

    // Capture current viewport or render an offline multi-sample high-quality still PNG.
    bool saveViewportScreenshot(const std::string& pngPath);
    bool renderAndSaveHighQualityStill(const std::string& pngPath, int samples = 16, std::string* outError = nullptr);

    // Record next spline flythrough directly to MP4 via ffmpeg.
    bool startVideoRecording(const std::string& outputPath, int fps = 30, std::string* outError = nullptr);
    void stopVideoRecording();
    bool isRecording() const noexcept;

signals:
    void frameRendered(const forest3d::FrameStats& stats);
    void rendererError(const QString& message);

protected:
    void initializeGL() override;
    void resizeGL(int w, int h) override;
    void paintGL() override;

    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;

private:
    void syncOrbitFromCamera();
    void updateCameraFromOrbit();
    void updateKeyboardCamera(float dt);
    void uploadPendingData();

    ForestRenderer             m_renderer;
    std::string                m_pakPath;
    std::string                m_terrainTexDir;
    bool                       m_pakDirty = false;
    std::shared_ptr<SceneData> m_pendingScene;
    bool                       m_sceneDirty = false;

    CameraState                m_camera;
    CameraMode                 m_camMode = CameraMode::Orbit;
    float                      m_orbitYawDeg = 35.0f;
    float                      m_orbitPitchDeg = 22.0f;
    float                      m_orbitDist = 220.0f;
    float                      m_flyYawDeg = 0.0f;
    float                      m_flyPitchDeg = -10.0f;
    float                      m_moveSpeed = 80.0f;

    QPoint                     m_lastMousePos;
    Qt::MouseButtons           m_mouseButtons = Qt::NoButton;
    QSet<int>                  m_keysDown;

    QTimer                     m_frameTimer;
    QElapsedTimer              m_clock;
    qint64                     m_lastTickNs = 0;

    VideoRecorder              m_recorder;
    std::vector<uint8_t>       m_readbackBuf;
};

}  // namespace forest3d
