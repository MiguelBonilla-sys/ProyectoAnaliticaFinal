# ProyectoAnaliticaFinal — Pipeline ETL + IA para Facturas

Pipeline completo de extracción, transformación, enriquecimiento NLP y segmentación ML sobre facturas PDF del dataset SuperStore. Alimenta el dashboard desplegado en [analitica-dashboard.vercel.app](https://analitica-dashboard-nine.vercel.app).

**Equipo:** Javier Mauricio Plata Parraga · Johan Camilo Mesa Rios · Juan Sebastián Fandiño Novoa · Miguel Ángel Bonilla Torres

---

## Problema de negocio

Las empresas reciben cientos de facturas en PDF con formatos distintos. Procesarlas manualmente es tedioso, propenso a errores y costoso. Este sistema automatiza la lectura, limpieza, enriquecimiento y análisis de esos documentos para convertirlos en datos accionables.

---

## Flujo técnico

```
PDFs SuperStore
      │
      ▼
 1. Muestreo (sampling.py)
    └─ random.seed(42) → reproducibilidad garantizada
      │
      ▼
 2. Extracción con IA local (extract.py + extract_ai.py)
    └─ Ollama (qwen2.5:7b) → HuggingFace API → regex fallback
      │
      ▼
 3. Limpieza y validación (transform.py)
    └─ |total − (subtotal − descuento + envío)| < $0.05
      │
      ▼
 4. NLP Enrichment (enrich.py)
    └─ MiniLM-L6-v2 embeddings → K-Means k=10 → etiquetas TF-IDF
      │
      ▼
 5. Segmentación ML (segment.py)
    └─ RFM → StandardScaler → K-Means k=4 → High Value / Loyal / At Risk / New
      │
      ▼
 6. Carga a Supabase (load.py)
    └─ DELETE + INSERT en lotes de 500
      │
      ▼
 7. Geocodificación (geocode_free.py)
    └─ Nominatim/OpenStreetMap para facturas internacionales
```

---

## Paso a paso técnico

### 1. Muestreo (`--sample`)

```python
import random
random.seed(SAMPLE_SEED)          # reproducible entre ejecuciones
chosen = random.sample(all_pdfs, min(SAMPLE_SIZE, len(all_pdfs)))
```

### 2. Extracción con IA local (`--extract`)

El sistema intenta primero extracción con **Ollama** (modelo `qwen2.5:7b` corriendo localmente), sin costo por token y sin enviar datos a la nube. Si falla, recurre a HuggingFace API y luego a regex.

```python
payload = json.dumps({
    "model": "qwen2.5:7b",
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},   # define 20 campos JSON
        {"role": "user",   "content": f"Extract invoice data:\n\n{text}"},
    ],
    "stream": False,
    "options": {"temperature": 0},   # determinismo total
}).encode()
```

El *system prompt* instruye al modelo devolver **solo** un JSON con 20 campos definidos (tipos, formatos, reglas). Reintenta hasta 3 veces con espera 0 s → 1 s → 3 s.

El nombre del cliente siempre se extrae del **nombre del archivo** (100 % confiable):

```python
# "001_Aaron Bergman_invoice.pdf" → "Aaron Bergman"
customer_name = path.stem.split("_", 2)[1]
```

Direcciones multilínea reconstruidas con space-join:

```python
addr   = " ".join(fragments).strip()
postal = re.search(r"\b(\d{5})\b", addr).group(1)
```

Todo corre en paralelo con `ThreadPoolExecutor`.

### 3. Limpieza (`--transform`)

```python
# Validación de integridad financiera
expected = subtotal - discount_amount.fillna(0) + shipping_fee.fillna(0)
df["valid"] = (df["total"] - expected).abs() < 0.05
```

### 4. NLP Enrichment (`--enrich`)

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode(unique_products, batch_size=64)

km = KMeans(n_clusters=10, random_state=42, n_init=10)
labels = km.fit_predict(embeddings)
```

Cada cluster recibe una etiqueta automática: TF-IDF sobre los productos del cluster → top 3 términos (ej. `"Chair / Manager / Indigo"`).

### 5. Segmentación ML (`--segment`)

```python
rfm = df.groupby("customer_name").agg(
    recency  = ("order_date", lambda x: (ref_date - x.max()).days),
    frequency= ("row_id", "count"),
    monetary = ("total", "sum"),
)
X = StandardScaler().fit_transform(rfm[["recency","frequency","monetary"]])
rfm["cluster"] = KMeans(n_clusters=4, random_state=42).fit_predict(X)

# Ranking automático de clusters
score = -recency + frequency * 10 + monetary / 100
# Mayor score → High Value, luego Loyal, At Risk, New
```

### 6. Carga a Supabase (`--load`)

```python
client.table("invoices").delete().neq("row_id", -999999).execute()  # truncar
for chunk in batches(records, 500):
    client.table("invoices").insert(chunk).execute()
```

### 7. Geocodificación (`--geocode`)

Para facturas internacionales sin ZIP estándar, Nominatim completa `lat/lon` a partir de ciudad + país.

---

## Resultados

| Métrica | Valor |
|---------|-------|
| Registros completos | 513 |
| Nulos | 0 % |
| Product themes (NLP) | 10 |
| Customer segments (ML) | 4 |
| Países distintos | 47 |

---

## Tecnologías

| Capa | Tecnología |
|------|------------|
| Extracción IA | Ollama `qwen2.5:7b` (local) · HuggingFace Inference API |
| Extracción fallback | pdfplumber + regex |
| Transform | pandas · pyarrow |
| NLP | sentence-transformers `all-MiniLM-L6-v2` |
| ML | scikit-learn K-Means · StandardScaler |
| Geocoding | geopy · Nominatim |
| Base de datos | Supabase (PostgreSQL) |
| Dashboard | React + Vite + Recharts + TailwindCSS |

---

## Setup

```bash
git clone https://github.com/MiguelBonilla-sys/ProyectoAnaliticaFinal.git
cd ProyectoAnaliticaFinal
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Crear `.env`:

```env
SUPABASE_URL=https://tu-proyecto.supabase.co
SUPABASE_SERVICE_KEY=tu-service-key
SUPABASE_ANON_KEY=tu-anon-key
SAMPLE_SIZE=600
SAMPLE_SEED=42
HF_API_TOKEN=tu-token           # opcional, para fallback HuggingFace
USE_AI_EXTRACTION=1             # 0 para forzar solo regex
OLLAMA_MODEL=qwen2.5:7b         # modelo Ollama local
OLLAMA_BASE_URL=http://localhost:11434
```

Ejecutar:

```bash
python -m src.actividadfinal.main --all

# O por pasos
python -m src.actividadfinal.main --sample
python -m src.actividadfinal.main --extract
python -m src.actividadfinal.main --transform
python -m src.actividadfinal.main --enrich
python -m src.actividadfinal.main --segment
python -m src.actividadfinal.main --load
python -m src.actividadfinal.main --geocode
```

---

## Estructura del proyecto

```
ActividadFinal/
├── src/actividadfinal/
│   ├── config.py        # paths, env vars, constantes
│   ├── sampling.py      # muestreo reproducible
│   ├── extract.py       # pdfplumber + regex (fallback)
│   ├── extract_ai.py    # Ollama + HuggingFace
│   ├── transform.py     # limpieza y validación
│   ├── enrich.py        # NLP product themes
│   ├── segment.py       # K-Means RFM
│   ├── load.py          # carga a Supabase
│   ├── geocode.py       # geocodificación
│   └── fill_state.py    # completar estados faltantes
├── data/                # parquets intermedios
├── main.py              # CLI
└── .env
```

---

## Licencia

MIT
