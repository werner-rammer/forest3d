#pragma once

#include "forest3d/ForestWidget.h"

#include <QLabel>
#include <QMainWindow>

#include <string>

namespace forest3d::viewer {

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    MainWindow(const std::string& pakPath,
               const std::string& terrainTexDir,
               const std::string& initialScene,
               const std::string& demPath,
               const std::string& pdbPath,
               QWidget* parent = nullptr);

private:
    void loadNamedScene(const std::string& name);

    ForestWidget* m_viewport = nullptr;
    QLabel*       m_statsLabel = nullptr;
    PakAssetData  m_pakMeta;
    SpeciesMapper m_mapper;
    std::shared_ptr<SceneData> m_currentScene;
    std::string   m_pakPath;
    std::string   m_terrainTexDir;
    std::string   m_demPath;
    std::string   m_pdbPath;
};

}  // namespace forest3d::viewer
