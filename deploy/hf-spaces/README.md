---
title: Terajana Demo - PLN TerraMind
emoji: "\u26A1"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# PLN TerraMind Monitor

AI-powered satellite infrastructure monitoring for **PLN (Perusahaan Listrik Negara)**, Indonesia's national electricity company.

## Features
- **Real Sentinel-2 satellite data** for 5 PLN power plant sites across Indonesia
- **AI-generated modalities**: SAR, DEM, LULC, NDVI from optical imagery
- **Analysis**: Vegetation encroachment, flood risk, land use change monitoring
- **Interactive map** with infrastructure overlay

## PLN Sites with Satellite Data
| Site | Province | Type | Capacity |
|------|----------|------|----------|
| PLTU Nagan Raya | Aceh | Coal | 210 MW |
| PLN Padang Hub | Sumatra Barat | Distribution | 150 MW |
| PLTA Saguling | Jawa Barat | Hydroelectric | 700 MW |
| PLTU Suralaya | Banten | Coal | 4,025 MW |
| PLTU Paiton | Jawa Timur | Coal | 4,710 MW |

## Technology
- **TerraMind** by IBM/ESA (ICCV 2025) - Any-to-any Earth Observation foundation model
- **TerraTorch** - Geospatial ML toolkit
- **Streamlit** - Interactive web dashboard

## Source
- [GitHub Repository](https://github.com/kuntumseroja/terajana-demo)
- [TerraMind Paper](https://arxiv.org/abs/2504.11171)
