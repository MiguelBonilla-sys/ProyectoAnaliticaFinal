# Proyecto Analítica de Datos - Pipeline ETL + ML

Pipeline completo de extracción, transformación, enriquecimiento y visualización de datos de facturas PDF.

## 📊 Resumen

- **600-1000 PDFs** procesados desde Superstore
- **ETL Pipeline** con pdfplumber + regex
- **NLP**: Product clustering con HuggingFace (MiniLM-L6-v2)
- **ML**: Customer segmentation con K-Means (RFM)
- **Dashboard**: React + Vite + Recharts + TailwindCSS

## 🛠️ Tecnologías

| Componente | Tecnología |
|------------|-------------|
| Extracción | pdfplumber, regex |
| Transform | pandas, pyarrow |
| NLP/Embeddings | sentence-transformers (MiniLM-L6-v2) |
| ML | scikit-learn (K-Means) |
| Database | Supabase |
| Dashboard | React 19, Vite, TailwindCSS, Recharts |

## 🚀 Uso

```bash
# Activar entorno virtual
cd ActividadFinal
.venv\Scripts\activate

# Pipeline completo
python -m src.actividadfinal.main --all

# Pasos individuales
python -m src.actividadfinal.main --sample    # Muestrear PDFs
python -m src.actividadfinal.main --extract   # Extraer datos
python -m src.actividadfinal.main --transform # Limpiar/validar
python -m src.actividadfinal.main --enrich    # Enriquecer con NLP
python -m src.actividadfinal.main --segment    # Segmentar clientes
python -m src.actividadfinal.main --load       # Cargar a Supabase
python -m src.actividadfinal.main --geocode    # Geocodificar postcodes
```

## 📁 Estructura

```
ActividadFinal/
├── src/actividadfinal/
│   ├── config.py         # Configuración y paths
│   ├── sampling.py       # Muestreo de PDFs
│   ├── extract.py        # Extracción de PDFs
│   ├── transform.py      # Limpieza y validación
│   ├── enrich.py         # NLP product themes
│   ├── segment.py        # K-Means RFM
│   ├── load.py           # Carga a Supabase
│   ├── geocode.py        # Nominatim geocoding
│   └── fill_state.py    # Llenar states
├── data/                 # Parquets intermedios
├── .env                  # Variables de entorno
└── main.py              # CLI del pipeline
```

## 🔧 Variables de Entorno

Crear `.env` con:

```env
SUPABASE_URL=...
SUPABASE_SERVICE_KEY=...
SUPABASE_ANON_KEY=...
SAMPLE_SIZE=1000
SAMPLE_SEED=42
```

## 📈 Resultados

- **513+ registros** completos en Supabase
- **10 product themes** (NLP clustering)
- **4 customer segments**: High Value, Loyal, At Risk, New
- **Geocodificación**: 513 con postal_code, 495 con state

## 🤖 AI en el Proyecto

### NLP (HuggingFace)
- Modelo: `sentence-transformers/all-MiniLM-L6-v2`
- 614 productos → 10 clusters temáticos
- Ejemplo: "HP Printer" + "Canon Toner" → "Printer/Ink/Toner"

### ML (K-Means RFM)
- Métricas: Recency, Frequency, Monetary
- 4 segmentos de clientes
- ClienteAt-Risk, New, Loyal, High Value

## 📝 Licencia

MIT