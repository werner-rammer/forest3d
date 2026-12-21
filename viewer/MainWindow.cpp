#include "MainWindow.h"
#include "SceneGenerators.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDockWidget>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSlider>
#include <QStatusBar>
#include <QVBoxLayout>
#include <QWidget>

#include <cmath>
#include <functional>
#include <vector>

namespace forest3d::viewer {

MainWindow::MainWindow(const std::string& pakPath,
                       const std::string& terrainTexDir,
                       const std::string& initialScene,
                       const std::string& demPath,
                       const std::string& pdbPath,
                       QWidget* parent)
    : QMainWindow(parent),
      m_pakPath(pakPath),
      m_terrainTexDir(terrainTexDir),
      m_demPath(demPath),
      m_pdbPath(pdbPath) {
    setWindowTitle("forest3d-viewer");
    resize(1280, 760);

    std::string err;
    if (!m_pakMeta.loadFromFile(m_pakPath, &err, false)) {
        QMessageBox::warning(this, "Asset Pack Error", QString::fromStdString(err));
    } else {
        m_mapper.init(m_pakMeta);
        m_pakMeta.releasePayloads();
    }

    m_viewport = new ForestWidget(this);
    m_viewport->setAssetPackPath(m_pakPath);
    m_viewport->setTerrainTextureDir(m_terrainTexDir);
    setCentralWidget(m_viewport);

    // Scrollable, grouped control dock
    auto* dock = new QDockWidget("Controls", this);
    dock->setMinimumWidth(290);
    auto* scroll = new QScrollArea(dock);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);

    auto* panel = new QWidget(scroll);
    auto* rootLayout = new QVBoxLayout(panel);
    rootLayout->setContentsMargins(6, 6, 6, 6);
    rootLayout->setSpacing(8);

    std::vector<std::function<void()>> resetActions;
    auto addSliderRow = [&](QFormLayout* form,
                            const QString& label,
                            float minVal,
                            float maxVal,
                            float defaultVal,
                            int steps,
                            int decimals,
                            const QString& suffix,
                            std::function<void(float)> onChange) -> QSlider* {
        auto* row = new QWidget(form->parentWidget());
        auto* hbox = new QHBoxLayout(row);
        hbox->setContentsMargins(0, 0, 0, 0);
        hbox->setSpacing(6);

        auto* slider = new QSlider(Qt::Horizontal, row);
        slider->setRange(0, steps);

        auto* valLabel = new QLabel(row);
        valLabel->setMinimumWidth(52);
        valLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);

        auto toSliderInt = [minVal, maxVal, steps](float v) {
            const float t = (v - minVal) / std::max(maxVal - minVal, 1e-6f);
            return std::clamp(static_cast<int>(std::lround(t * steps)), 0, steps);
        };
        auto fromSliderInt = [minVal, maxVal, steps](int iv) {
            const float t = static_cast<float>(iv) / static_cast<float>(steps);
            return minVal + t * (maxVal - minVal);
        };
        auto updateLabel = [valLabel, decimals, suffix](float v) {
            valLabel->setText(QString::number(v, 'f', decimals) + suffix);
        };

        const int initInt = toSliderInt(defaultVal);
        slider->setValue(initInt);
        updateLabel(fromSliderInt(initInt));

        connect(slider, &QSlider::valueChanged, this, [fromSliderInt, updateLabel, onChange](int iv) {
            const float v = fromSliderInt(iv);
            updateLabel(v);
            onChange(v);
        });

        resetActions.push_back([slider, toSliderInt, defaultVal]() {
            slider->setValue(toSliderInt(defaultVal));
        });

        hbox->addWidget(slider, 1);
        hbox->addWidget(valLabel);
        form->addRow(label, row);
        return slider;
    };

    const RenderSettings defaults{};

    // --- Group 1: Scene & Camera ---
    auto* grpScene = new QGroupBox("Scene & Camera", panel);
    auto* formScene = new QFormLayout(grpScene);

    auto* sceneCombo = new QComboBox(grpScene);
    sceneCombo->addItems({"gallery", "valley", "dataset"});
    sceneCombo->setCurrentText(QString::fromStdString(initialScene));
    formScene->addRow("Scene:", sceneCombo);

    auto* camCombo = new QComboBox(grpScene);
    camCombo->addItems({"Orbit", "WASD Flyover"});
    formScene->addRow("Camera:", camCombo);

    auto* presetRow = new QWidget(grpScene);
    auto* presetLayout = new QHBoxLayout(presetRow);
    presetLayout->setContentsMargins(0, 0, 0, 0);
    presetLayout->setSpacing(6);
    auto* btnOverview = new QPushButton("Overview", presetRow);
    auto* btnCloseup = new QPushButton("Closeup", presetRow);
    presetLayout->addWidget(btnOverview);
    presetLayout->addWidget(btnCloseup);
    formScene->addRow("Preset:", presetRow);

    QSlider* fovSlider = addSliderRow(
        formScene, "FOV:", 30.0f, 80.0f, 50.0f, 100, 0, QString::fromUtf8("\u00B0"),
        [this](float v) { m_viewport->setFovDeg(v); });
    // Exclude FOV from RenderSettings reset so scene camera FOV isn't unexpectedly jumped
    resetActions.pop_back();
    rootLayout->addWidget(grpScene);

    // --- Group 2: Atmosphere & Sky ---
    auto* grpAtmo = new QGroupBox("Atmosphere & Sky", panel);
    auto* formAtmo = new QFormLayout(grpAtmo);
    addSliderRow(formAtmo, "Sun Azimuth:", 0.0f, 360.0f, defaults.sun_azimuth_deg, 360, 0, QString::fromUtf8("\u00B0"),
                 [this](float v) { m_viewport->renderer().settings().sun_azimuth_deg = v; });
    addSliderRow(formAtmo, "Sun Elevation:", 3.0f, 85.0f, defaults.sun_elevation_deg, 164, 1, QString::fromUtf8("\u00B0"),
                 [this](float v) { m_viewport->renderer().settings().sun_elevation_deg = v; });
    addSliderRow(formAtmo, "Sun Intensity:", 0.20f, 2.50f, defaults.sun_intensity, 230, 2, "",
                 [this](float v) { m_viewport->renderer().settings().sun_intensity = v; });
    addSliderRow(formAtmo, "Sky/Ambient:", 0.20f, 2.50f, defaults.ambient_intensity, 230, 2, "",
                 [this](float v) { m_viewport->renderer().settings().ambient_intensity = v; });
    addSliderRow(formAtmo, "Fog Density:", 0.0f, 0.0010f, defaults.fog_density, 200, 5, "",
                 [this](float v) { m_viewport->renderer().settings().fog_density = v; });
    addSliderRow(formAtmo, "Fog Falloff:", 0.0f, 3.0f, defaults.fog_height_falloff, 150, 2, "",
                 [this](float v) { m_viewport->renderer().settings().fog_height_falloff = v; });
    addSliderRow(formAtmo, "Sky Turbidity:", 0.0f, 1.50f, defaults.sky_turbidity, 150, 2, "",
                 [this](float v) { m_viewport->renderer().settings().sky_turbidity = v; });
    rootLayout->addWidget(grpAtmo);

    // --- Group 3: Lightness & Grading ---
    auto* grpGrade = new QGroupBox("Lightness & Grading", panel);
    auto* formGrade = new QFormLayout(grpGrade);
    addSliderRow(formGrade, "Exposure:", 0.30f, 2.50f, defaults.exposure, 220, 2, "",
                 [this](float v) { m_viewport->renderer().settings().exposure = v; });
    addSliderRow(formGrade, "Contrast:", 0.60f, 1.60f, defaults.contrast, 200, 2, "",
                 [this](float v) { m_viewport->renderer().settings().contrast = v; });
    addSliderRow(formGrade, "Saturation:", 0.00f, 2.00f, defaults.saturation, 200, 2, "",
                 [this](float v) { m_viewport->renderer().settings().saturation = v; });
    addSliderRow(formGrade, "Foliage Warmth:", -0.50f, 0.50f, defaults.foliage_warmth, 200, 2, "",
                 [this](float v) { m_viewport->renderer().settings().foliage_warmth = v; });
    addSliderRow(formGrade, "Day of Year:", 1.0f, 365.0f, defaults.season_day_of_yr, 364, 0, "",
                 [this](float v) { m_viewport->renderer().settings().season_day_of_yr = v; });
    addSliderRow(formGrade, "Wind Strength:", 0.00f, 1.50f, defaults.wind_strength, 150, 2, "",
                 [this](float v) { m_viewport->renderer().settings().wind_strength = v; });
    rootLayout->addWidget(grpGrade);

    // --- Group 4: LOD & Quality ---
    auto* grpQual = new QGroupBox("LOD & Quality", panel);
    auto* formQual = new QFormLayout(grpQual);

    auto* lodCombo = new QComboBox(grpQual);
    lodCombo->addItems({"Auto", "Force LOD 0", "Force LOD 1", "Force LOD 2", "Force LOD 3"});
    formQual->addRow("LOD Mode:", lodCombo);

    addSliderRow(formQual, "LOD Bias:", 0.50f, 4.00f, defaults.lod_bias, 140, 2, QString::fromUtf8("\u00D7"),
                 [this](float v) { m_viewport->renderer().settings().lod_bias = v; });

    auto* cbShadow = new QCheckBox("Cascaded Shadows", grpQual);
    cbShadow->setChecked(defaults.enable_shadows);
    formQual->addRow(cbShadow);
    addSliderRow(formQual, "Shadow Str.:", 0.00f, 1.00f, defaults.shadow_strength, 100, 2, "",
                 [this](float v) { m_viewport->renderer().settings().shadow_strength = v; });

    auto* cbSsao = new QCheckBox("SSAO", grpQual);
    cbSsao->setChecked(defaults.enable_ssao);
    formQual->addRow(cbSsao);
    addSliderRow(formQual, "SSAO Str.:", 0.00f, 1.00f, defaults.ssao_strength, 100, 2, "",
                 [this](float v) { m_viewport->renderer().settings().ssao_strength = v; });

    auto* cbUnderstory = new QCheckBox("Understory", grpQual);
    cbUnderstory->setChecked(defaults.enable_understory);
    formQual->addRow(cbUnderstory);

    auto* cbDeadwood = new QCheckBox("Deadwood", grpQual);
    cbDeadwood->setChecked(defaults.enable_deadwood);
    formQual->addRow(cbDeadwood);
    rootLayout->addWidget(grpQual);

    // --- Group 5: Capture ---
    auto* grpCap = new QGroupBox("Capture", panel);
    auto* capLayout = new QVBoxLayout(grpCap);
    auto* capForm = new QFormLayout();
    auto* samplesCombo = new QComboBox(grpCap);
    samplesCombo->addItem("8x", 8);
    samplesCombo->addItem("16x", 16);
    samplesCombo->addItem("32x", 32);
    samplesCombo->setCurrentIndex(1);  // Default 16x
    capForm->addRow("HQ Samples:", samplesCombo);
    capLayout->addLayout(capForm);

    auto* btnHqStill = new QPushButton("Render HQ Still (PNG)...", grpCap);
    auto* btnScreenshot = new QPushButton("Save Screenshot...", grpCap);
    auto* recBtn = new QPushButton("Record MP4", grpCap);
    auto* btnReset = new QPushButton("Reset Controls", grpCap);
    capLayout->addWidget(btnHqStill);
    capLayout->addWidget(btnScreenshot);
    capLayout->addWidget(recBtn);
    capLayout->addWidget(btnReset);
    rootLayout->addWidget(grpCap);

    rootLayout->addStretch(1);
    scroll->setWidget(panel);
    dock->setWidget(scroll);
    addDockWidget(Qt::RightDockWidgetArea, dock);

    m_statsLabel = new QLabel("Ready", this);
    statusBar()->addPermanentWidget(m_statsLabel);

    auto syncFovSlider = [fovSlider](float fovDeg) {
        const float t = (fovDeg - 30.0f) / 50.0f;
        fovSlider->blockSignals(true);
        fovSlider->setValue(std::clamp(static_cast<int>(std::lround(t * 100.0f)), 0, 100));
        fovSlider->blockSignals(false);
        // Trigger label update via emit without altering camera unnecessarily
        emit fovSlider->valueChanged(fovSlider->value());
    };

    connect(sceneCombo, &QComboBox::currentTextChanged, this, [this, syncFovSlider](const QString& t) {
        loadNamedScene(t.toStdString());
        if (m_currentScene) syncFovSlider(m_currentScene->defaultCamera.fov_deg);
    });
    connect(camCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int i) {
        m_viewport->setCameraMode(i == 0 ? ForestWidget::CameraMode::Orbit : ForestWidget::CameraMode::Flyover);
    });
    connect(btnOverview, &QPushButton::clicked, this, [this, syncFovSlider]() {
        if (!m_currentScene) return;
        m_viewport->applyPresetCamera(m_currentScene->defaultCamera);
        syncFovSlider(m_currentScene->defaultCamera.fov_deg);
    });
    connect(btnCloseup, &QPushButton::clicked, this, [this, syncFovSlider]() {
        if (!m_currentScene) return;
        m_viewport->applyPresetCamera(m_currentScene->closeupCamera);
        syncFovSlider(m_currentScene->closeupCamera.fov_deg);
    });

    connect(lodCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int i) {
        m_viewport->renderer().setForceLod(i - 1);
    });
    connect(cbShadow, &QCheckBox::toggled, this, [this](bool on) {
        m_viewport->renderer().settings().enable_shadows = on;
    });
    connect(cbSsao, &QCheckBox::toggled, this, [this](bool on) {
        m_viewport->renderer().settings().enable_ssao = on;
    });
    connect(cbUnderstory, &QCheckBox::toggled, this, [this](bool on) {
        m_viewport->renderer().settings().enable_understory = on;
    });
    connect(cbDeadwood, &QCheckBox::toggled, this, [this](bool on) {
        m_viewport->renderer().settings().enable_deadwood = on;
    });

    connect(btnHqStill, &QPushButton::clicked, this, [this, samplesCombo]() {
        const QString out = QFileDialog::getSaveFileName(this, "Save High-Quality Still PNG", "hq_still.png", "PNG (*.png)");
        if (out.isEmpty()) return;
        const int samples = samplesCombo->currentData().toInt();
        QApplication::setOverrideCursor(Qt::WaitCursor);
        statusBar()->showMessage(QString("Rendering %1x HQ still...").arg(samples));
        QElapsedTimer timer;
        timer.start();
        std::string err;
        const bool ok = m_viewport->renderAndSaveHighQualityStill(out.toStdString(), samples, &err);
        QApplication::restoreOverrideCursor();
        if (ok) {
            const double sec = timer.elapsed() * 0.001;
            statusBar()->showMessage(QString("Saved HQ still (%1x) to %2 in %3 s")
                                         .arg(samples)
                                         .arg(out)
                                         .arg(sec, 0, 'f', 2),
                                     10000);
        } else {
            QMessageBox::warning(this, "HQ Still Error", QString::fromStdString(err));
        }
    });

    connect(btnScreenshot, &QPushButton::clicked, this, [this]() {
        const QString out = QFileDialog::getSaveFileName(this, "Save Screenshot", "screenshot.png", "PNG (*.png)");
        if (out.isEmpty()) return;
        if (m_viewport->saveViewportScreenshot(out.toStdString())) {
            statusBar()->showMessage(QString("Saved screenshot to %1").arg(out), 6000);
        } else {
            QMessageBox::warning(this, "Screenshot Error", "Failed to save screenshot PNG.");
        }
    });

    connect(recBtn, &QPushButton::clicked, this, [this, recBtn]() {
        if (m_viewport->isRecording()) {
            m_viewport->stopVideoRecording();
            recBtn->setText("Record MP4");
        } else {
            const QString out = QFileDialog::getSaveFileName(this, "Save MP4 Flythrough", "flythrough.mp4", "MP4 (*.mp4)");
            if (!out.isEmpty()) {
                std::string err;
                if (m_viewport->startVideoRecording(out.toStdString(), 30, &err)) {
                    recBtn->setText("Stop Recording");
                } else {
                    QMessageBox::warning(this, "Recording Error", QString::fromStdString(err));
                }
            }
        }
    });

    connect(btnReset, &QPushButton::clicked, this, [this, resetActions, lodCombo, cbShadow, cbSsao, cbUnderstory, cbDeadwood, defaults]() {
        for (const auto& fn : resetActions) fn();
        lodCombo->setCurrentIndex(0);
        cbShadow->setChecked(defaults.enable_shadows);
        cbSsao->setChecked(defaults.enable_ssao);
        cbUnderstory->setChecked(defaults.enable_understory);
        cbDeadwood->setChecked(defaults.enable_deadwood);
        m_viewport->renderer().settings() = defaults;
        m_viewport->renderer().setForceLod(-1);
        statusBar()->showMessage("Reset controls to defaults", 4000);
    });

    connect(m_viewport, &ForestWidget::frameRendered, this, [this](const FrameStats& st) {
        const double vramMb = static_cast<double>(st.vramTotalBytes) / (1024.0 * 1024.0);
        m_statsLabel->setText(QString("GPU: %1 ms | Trees: %2 | VRAM: %3 MB")
                                  .arg(st.totalGpuMs, 0, 'f', 2)
                                  .arg(st.totalInstances)
                                  .arg(vramMb, 0, 'f', 1));
    });
    connect(m_viewport, &ForestWidget::rendererError, this, [this](const QString& msg) {
        QMessageBox::critical(this, "Renderer Error", msg);
    });

    loadNamedScene(initialScene);
    if (m_currentScene) syncFovSlider(m_currentScene->defaultCamera.fov_deg);
}

void MainWindow::loadNamedScene(const std::string& name) {
    if (!m_pakMeta.isLoaded()) return;
    auto scene = std::make_shared<SceneData>();
    if (name == "gallery") {
        *scene = buildGalleryScene(m_pakMeta, m_mapper);
    } else if (name == "valley") {
        *scene = buildValleyStressScene(m_pakMeta, m_mapper, 1500000);
    } else if (name == "dataset") {
        std::string warn, err;
        if (!buildDatasetScene(m_pakMeta, m_mapper, m_demPath, m_pdbPath, *scene, &warn, &err)) {
            QMessageBox::warning(this, "Dataset Load Error", QString::fromStdString(err));
            return;
        }
        if (!warn.empty()) statusBar()->showMessage(QString::fromStdString(warn), 8000);
    }
    m_currentScene = scene;
    m_viewport->setScene(scene);
}

}  // namespace forest3d::viewer
