"""Genera el documento Word del Proyecto Integrado de Analítica de Facturas con IA."""
from pathlib import Path
import io

# ── Diagrama pipeline ─────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def create_pipeline_diagram() -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(14, 3.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    stages = [
        ("500 PDFs\nSuperStore", 1.1, "#2C3E50"),
        ("Extracción\nIA + Regex", 3.3, "#E67E22"),
        ("Transformación\nPandas", 5.5, "#27AE60"),
        ("Enriquecimiento\nNLP + KMeans", 7.7, "#8E44AD"),
        ("Segmentación\nRFM + KMeans", 9.9, "#2980B9"),
        ("Supabase\nPostgreSQL", 12.1, "#1ABC9C"),
    ]
    bw, bh, yc = 1.7, 1.1, 2.2

    for label, x, color in stages:
        rect = mpatches.FancyBboxPatch(
            (x - bw / 2, yc - bh / 2), bw, bh,
            boxstyle="round,pad=0.12",
            facecolor=color, edgecolor="white", linewidth=2.5, alpha=0.93,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x, yc, label, ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold",
                multialignment="center", zorder=4)

    for i in range(len(stages) - 1):
        x1 = stages[i][1] + bw / 2 + 0.05
        x2 = stages[i + 1][1] - bw / 2 - 0.05
        ax.annotate(
            "", xy=(x2, yc), xytext=(x1, yc),
            arrowprops=dict(arrowstyle="-|>", color="#888888",
                            lw=2, mutation_scale=16),
            zorder=2,
        )

    subtexts = [
        (stages[1][1], "Ollama qwen2.5:7b\n(local · sin costo)", "#E67E22"),
        (stages[3][1], "all-MiniLM-L6-v2\n10 temas producto", "#8E44AD"),
        (stages[4][1], "4 segmentos\nHigh Value · Loyal…", "#2980B9"),
    ]
    for x, txt, color in subtexts:
        ax.text(x, yc - bh / 2 - 0.25, txt,
                ha="center", va="top", fontsize=7, color=color, style="italic",
                multialignment="center")

    ax.text(7, 3.55, "Pipeline ETL + IA — Proyecto Analítica de Facturas",
            ha="center", va="center", fontsize=10, fontweight="bold",
            color="#2C3E50")

    plt.tight_layout(pad=0.3)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=160, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf


def create_rfm_diagram() -> io.BytesIO:
    """Diagrama de segmentos RFM como scatter plot ilustrativo."""
    import numpy as np
    np.random.seed(42)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor("white")

    segments = {
        "High Value":  (dict(recency=(1, 20),  frequency=(8, 15), monetary=(800, 1500)), "#E74C3C"),
        "Loyal":       (dict(recency=(10, 40), frequency=(5, 10),  monetary=(400, 800)),  "#E67E22"),
        "At Risk":     (dict(recency=(60, 120),frequency=(2, 5),   monetary=(100, 400)),  "#95A5A6"),
        "New":         (dict(recency=(1, 15),  frequency=(1, 3),   monetary=(50, 300)),   "#3498DB"),
    }

    for label, (ranges, color) in segments.items():
        n = 40
        rec = np.random.uniform(*ranges["recency"], n)
        freq = np.random.uniform(*ranges["frequency"], n)
        mon = np.random.uniform(*ranges["monetary"], n)
        ax.scatter(rec, freq, s=mon / 10, color=color, alpha=0.65,
                   label=label, edgecolors="white", linewidth=0.5)

    ax.set_xlabel("Recencia (días desde última compra)", fontsize=9)
    ax.set_ylabel("Frecuencia (número de pedidos)", fontsize=9)
    ax.set_title("Segmentación RFM de clientes (KMeans, k=4)\n"
                 "Tamaño del punto ∝ Valor monetario",
                 fontsize=9.5, fontweight="bold", color="#2C3E50")
    ax.legend(framealpha=0.9, fontsize=8.5)
    ax.set_facecolor("#FAFAFA")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf


def create_category_diagram() -> io.BytesIO:
    """Treemap-style bar chart de categorías de gasto."""
    import numpy as np

    categories = ["Technology", "Furniture", "Office Supplies"]
    values = [42, 35, 23]
    colors = ["#2980B9", "#8E44AD", "#27AE60"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("white")

    # Lollipop horizontal
    ax1 = axes[0]
    y_pos = range(len(categories))
    ax1.hlines(y_pos, 0, values, color=colors, linewidth=3, alpha=0.8)
    ax1.scatter(values, y_pos, s=180, color=colors, zorder=5,
                edgecolors="white", linewidth=1.5)
    for i, (v, c) in enumerate(zip(values, categories)):
        ax1.text(v + 0.8, i, f"{v}%", va="center", fontsize=9.5, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(categories, fontsize=9)
    ax1.set_xlabel("Porcentaje del gasto total", fontsize=9)
    ax1.set_title("Distribución por categoría", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, 55)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(left=False)
    ax1.set_facecolor("#FAFAFA")
    ax1.grid(axis="x", alpha=0.3, linestyle="--")

    # Donut
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        values, labels=categories, colors=colors,
        autopct="%1.0f%%", pctdistance=0.75,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
        startangle=90, textprops={"fontsize": 9},
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight("bold")
        at.set_color("white")
    ax2.set_title("Gasto por categoría (donut)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf


# ── Helpers Word ──────────────────────────────────────────────────────────────
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def set_cell_bg(cell, hex_color: str):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_placeholder(doc, label: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"[ PANTALLAZO: {label} ]")
    run.font.color.rgb = RGBColor(160, 160, 160)
    run.font.italic = True
    run.font.size = Pt(9.5)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)


def add_caption(doc, text: str):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(8.5)
    p.runs[0].font.italic = True
    p.runs[0].font.color.rgb = RGBColor(100, 100, 100)
    p.paragraph_format.space_after = Pt(10)


def header_row(table, headers, bg="1F3864"):
    hdr = table.rows[0].cells
    for cell, text in zip(hdr, headers):
        cell.text = text
        run = cell.paragraphs[0].runs[0] if cell.paragraphs[0].runs else cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.font.size = Pt(9)
        set_cell_bg(cell, bg)


def add_table_row(table, values, font_size=8.5, mono_cols=None):
    row = table.add_row()
    mono_cols = mono_cols or []
    for i, (cell, text) in enumerate(zip(row.cells, values)):
        cell.text = str(text)
        run = cell.paragraphs[0].runs[0] if cell.paragraphs[0].runs else cell.paragraphs[0].add_run(str(text))
        run.font.size = Pt(font_size)
        if i in mono_cols:
            run.font.name = "Courier New"


# ── Documento principal ───────────────────────────────────────────────────────
def build_document() -> Document:
    doc = Document()

    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.5)

    # ── PORTADA ───────────────────────────────────────────────────────────────
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("PROYECTO INTEGRADO DE ANALÍTICA DE FACTURAS\nCON INTELIGENCIA ARTIFICIAL")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)

    doc.add_paragraph()
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("Documentación técnica paso a paso y análisis ejecutivo")
    r2.font.size = Pt(13)
    r2.font.color.rgb = RGBColor(0x70, 0x70, 0x70)
    r2.italic = True

    for _ in range(3):
        doc.add_paragraph()

    for label, value in [
        ("Materia:", "Analítica de Datos"),
        ("Entrega:", "Proyecto Final Integrado"),
        ("Fecha:", "Mayo 2025"),
        ("Integrantes:", "[Nombres del equipo]"),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{label}  ")
        r.bold = True
        r.font.size = Pt(11)
        p.add_run(value).font.size = Pt(11)

    doc.add_page_break()

    # ── TABLA DE CONTENIDO ────────────────────────────────────────────────────
    doc.add_heading("Tabla de contenido", level=1)
    toc = [
        ("1.", "Descripción del problema de negocio"),
        ("2.", "Arquitectura de la solución"),
        ("3.", "Etapa 1 — Recolección de documentos"),
        ("4.", "Etapa 2 — Extracción de información con IA"),
        ("5.", "Etapa 3 — Estructuración y calidad de datos"),
        ("6.", "Etapa 4 — Almacenamiento en Supabase"),
        ("7.", "Etapa 5 — Visualización y dashboard"),
        ("8.", "Etapa 6 — Análisis ejecutivo"),
        ("9.", "Reflexión sobre el uso de inteligencia artificial"),
        ("10.", "Conclusiones"),
    ]
    for num, title in toc:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(f"{num}  ")
        r.bold = True
        p.add_run(title)
    doc.add_page_break()

    # ── 1. PROBLEMA DE NEGOCIO ────────────────────────────────────────────────
    doc.add_heading("1. Descripción del problema de negocio", level=1)
    doc.add_paragraph(
        "Las empresas reciben diariamente facturas, recibos y comprobantes de gasto "
        "en formatos distintos, muchas veces en PDF, sin estructura homogénea. Procesar "
        "manualmente estos documentos implica alto riesgo de error, lentitud y pérdida de "
        "trazabilidad. La acumulación de facturas sin procesar impide analizar el comportamiento "
        "del gasto, identificar proveedores clave o detectar oportunidades de ahorro."
    )
    doc.add_paragraph(
        "Este proyecto simula esa necesidad real: una empresa necesita transformar facturas en "
        "PDF en datos estructurados, almacenados y visualizados para apoyar decisiones de compra, "
        "control de costos y gestión de proveedores."
    )

    doc.add_heading("Objetivo general", level=2)
    doc.add_paragraph(
        "Diseñar y construir un pipeline automatizado que extraiga información de facturas en PDF "
        "usando inteligencia artificial, estructure los datos, los almacene en una base de datos en "
        "la nube y los presente en un dashboard orientado a la toma de decisiones."
    )

    doc.add_heading("Objetivos específicos", level=2)
    for obj in [
        "Recolectar un conjunto representativo de facturas en formato PDF.",
        "Usar un modelo de lenguaje (LLM) local para extraer datos clave de cada factura.",
        "Limpiar, validar y estructurar los datos extraídos.",
        "Enriquecer los datos con clasificación temática de productos (NLP + clustering).",
        "Segmentar clientes por valor usando análisis RFM y KMeans.",
        "Almacenar los datos procesados en Supabase (PostgreSQL en la nube).",
        "Construir un dashboard interactivo para el análisis ejecutivo.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    doc.add_page_break()

    # ── 2. ARQUITECTURA ───────────────────────────────────────────────────────
    doc.add_heading("2. Arquitectura de la solución", level=1)
    doc.add_paragraph(
        "La solución se organiza como un pipeline ETL enriquecido con módulos de inteligencia "
        "artificial. El flujo completo se ejecuta con el comando "
        "python main.py --all --force-sample desde la raíz del proyecto."
    )

    diag_buf = create_pipeline_diagram()
    doc.add_picture(diag_buf, width=Inches(6.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Figura 1. Pipeline ETL + IA — extracción, transformación, enriquecimiento, segmentación y carga.")

    doc.add_heading("Tecnologías utilizadas", level=2)
    tech_tbl = doc.add_table(rows=1, cols=3)
    tech_tbl.style = "Table Grid"
    header_row(tech_tbl, ["Componente", "Tecnología", "Justificación"])
    for row in [
        ("Lenguaje", "Python 3.13", "Ecosistema robusto de IA y datos"),
        ("Extracción PDF", "pdfplumber", "Lectura confiable de texto en PDF"),
        ("IA generativa", "Ollama + qwen2.5:7b", "LLM local, sin costo de API, alta precisión en JSON"),
        ("Fallback extracción", "Regex (módulo re)", "Respaldo automático si el LLM falla"),
        ("Transformación", "pandas + numpy", "Limpieza, tipado y validación de datos"),
        ("Embeddings NLP", "SentenceTransformer\n(all-MiniLM-L6-v2)", "Representación semántica de nombres de producto"),
        ("Clustering", "scikit-learn KMeans", "Agrupación de temas de producto y segmentos RFM"),
        ("Base de datos", "Supabase (PostgreSQL)", "Almacenamiento en la nube con RLS"),
        ("Concurrencia", "ThreadPoolExecutor", "Procesamiento paralelo de PDFs (I/O-bound)"),
        ("Gestión entorno", "uv (PEP 517)", "Reproducibilidad del entorno"),
    ]:
        add_table_row(tech_tbl, row, mono_cols=[1])

    doc.add_page_break()

    # ── 3. RECOLECCIÓN ────────────────────────────────────────────────────────
    doc.add_heading("3. Etapa 1 — Recolección de documentos", level=1)
    doc.add_paragraph(
        "Para garantizar privacidad y cumplir con la restricción de no usar documentos con "
        "información sensible, se utilizó el dataset público SuperStore, ampliamente empleado "
        "en educación de analítica de datos. Las facturas son documentos ficticios que representan "
        "compras de una tienda minorista con datos completamente sintéticos."
    )

    doc.add_heading("Características del conjunto de datos", level=2)
    char_tbl = doc.add_table(rows=1, cols=2)
    char_tbl.style = "Table Grid"
    header_row(char_tbl, ["Característica", "Detalle"], bg="2E75B6")
    for row in [
        ("Formato", "PDF — una factura por archivo"),
        ("Volumen", "500 facturas (muestra aleatoria, semilla=42 reproducible)"),
        ("Nomenclatura", "invoice_<NombreCliente>_<ID>.pdf"),
        ("Contenido", "N.° factura, fecha, modo envío, dirección, productos, cantidades, precios, descuentos, totales"),
        ("Cobertura geográfica", "EE. UU., Europa, Asia, América Latina"),
        ("Privacidad", "Sin datos reales — dataset público de práctica (SuperStore)"),
    ]:
        add_table_row(char_tbl, row)

    doc.add_paragraph()
    add_placeholder(doc, "Carpeta de facturas PDF — estructura de archivos en el explorador")
    add_placeholder(doc, "Ejemplo de factura abierta en un visor PDF")

    doc.add_heading("Código: selección reproducible de la muestra", level=2)
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(1)
    run = p.add_run(
        "# sampling.py\n"
        "paths = sorted(FACTURAS_DIR.glob('*.pdf'))\n"
        "random.seed(SAMPLE_SEED)           # semilla = 42\n"
        "sample = random.sample(paths, min(SAMPLE_SIZE, len(paths)))"
    )
    run.font.name = "Courier New"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(30, 100, 30)

    doc.add_page_break()

    # ── 4. EXTRACCIÓN ─────────────────────────────────────────────────────────
    doc.add_heading("4. Etapa 2 — Extracción de información con IA", level=1)
    doc.add_paragraph(
        "Cada factura PDF se procesa con pdfplumber para obtener el texto crudo. "
        "Ese texto se envía al LLM local (qwen2.5:7b vía Ollama) con un prompt estructurado "
        "que pide exactamente los 20 campos del esquema en formato JSON."
    )

    doc.add_heading("Flujo de extracción (AI-first + fallback)", level=2)
    for step in [
        "1. pdfplumber.open(path) → extrae texto de la primera página.",
        "2. El nombre del cliente se extrae del nombre del archivo (100% confiable).",
        "3. Si USE_AI_EXTRACTION=1 y Ollama activo: se llama a extract_one_ai(texto).",
        "4. El LLM devuelve JSON con los 20 campos del esquema.",
        "5. Si el JSON es inválido o fallan campos críticos (row_id, total): "
           "se activa el fallback regex (_extract_one_regex).",
        "6. Cada registro guarda el campo _extracted_by: 'ai' o 'regex'.",
    ]:
        doc.add_paragraph(step, style="List Bullet")

    doc.add_heading("Decisión técnica: Ollama + qwen2.5:7b", level=2)
    doc.add_paragraph(
        "Se eligió Ollama como servidor de inferencia local y qwen2.5:7b como modelo por "
        "las siguientes razones:"
    )
    for reason in [
        "Sin costo de API — el modelo corre en la máquina local, sin servicios de pago.",
        "Sin límites de tasa (rate limits) — se procesan todas las facturas sin interrupciones.",
        "Privacidad total — los textos de las facturas nunca salen del entorno local.",
        "qwen2.5:7b tiene excelente precisión en extracción JSON estructurada.",
        "Fallback garantizado — si Ollama no está activo, el sistema usa regex automáticamente.",
    ]:
        doc.add_paragraph(reason, style="List Bullet")

    doc.add_heading("Campos extraídos por el LLM", level=2)
    fields_tbl = doc.add_table(rows=1, cols=3)
    fields_tbl.style = "Table Grid"
    header_row(fields_tbl, ["Campo", "Tipo", "Descripción"])
    for row in [
        ("row_id", "INTEGER", "Número de factura (tras '#')"),
        ("order_id", "TEXT", "ID del pedido (ej. CA-2012-123456)"),
        ("order_date", "DATE", "Fecha — convertida a ISO YYYY-MM-DD"),
        ("ship_mode", "TEXT", "First / Second / Standard / Same Day Class"),
        ("postal_code", "TEXT", "ZIP de 5 dígitos o null"),
        ("city / state / country", "TEXT", "Ubicación geográfica"),
        ("product_name", "TEXT", "Nombre completo del producto"),
        ("sub_category / category", "TEXT", "Clasificación del producto"),
        ("product_id", "TEXT", "SKU del producto (ej. FUR-CH-4421)"),
        ("quantity", "INTEGER", "Unidades compradas"),
        ("unit_cost", "NUMERIC", "Precio unitario (columna Rate)"),
        ("subtotal", "NUMERIC", "Antes de descuento"),
        ("discount_pct / amount", "NUMERIC", "Porcentaje y monto del descuento"),
        ("shipping_fee", "NUMERIC", "Costo de envío"),
        ("total", "NUMERIC", "Total de la factura"),
        ("balance_due", "NUMERIC", "Saldo a pagar"),
    ]:
        add_table_row(fields_tbl, row, mono_cols=[0])

    doc.add_paragraph()
    add_placeholder(doc, "Terminal — smoke test mostrando [AI] invoice_xxx.pdf con JSON extraído")
    add_placeholder(doc, "Comparación: campo city='Saint' (regex) vs 'Saint Petersburg' (IA)")

    doc.add_page_break()

    # ── 5. TRANSFORMACIÓN ─────────────────────────────────────────────────────
    doc.add_heading("5. Etapa 3 — Estructuración y calidad de datos", level=1)
    doc.add_paragraph(
        "El módulo de transformación aplica reglas de limpieza, tipado, validación financiera "
        "y enriquecimiento antes de cargar los datos a Supabase."
    )

    doc.add_heading("Pasos de la transformación", level=2)
    for name, desc in [
        ("Eliminación de errores",
         "Se descartan registros donde la extracción falló o no se identificó el row_id."),
        ("Conversión de tipos",
         "order_date → datetime, totales → float64, cantidades → Int64 (nullable)."),
        ("Limpieza de strings",
         "Strip de espacios; 'None' y 'nan' se reemplazan por pd.NA."),
        ("Validación financiera",
         "Se verifica: total ≈ subtotal − discount_amount + shipping_fee (tolerancia $0.05). "
         "Registros inválidos se marcan con valid=False para revisión."),
        ("Enriquecimiento NLP (product_theme)",
         "SentenceTransformer codifica nombres de producto como vectores. "
         "KMeans (k=10) agrupa productos semánticamente similares. "
         "TF-IDF etiqueta cada cluster con sus términos más representativos."),
        ("Segmentación RFM (customer_segment)",
         "Por cliente: Recencia (días desde última compra), Frecuencia (n.° pedidos), "
         "Valor Monetario (suma total). KMeans (k=4) asigna uno de cuatro segmentos: "
         "High Value, Loyal, At Risk, New."),
    ]:
        p = doc.add_paragraph()
        r = p.add_run(f"{name}: ")
        r.bold = True
        r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
        p.add_run(desc)
        p.paragraph_format.space_after = Pt(5)

    doc.add_heading("Regla de validación financiera", level=2)
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(1)
    run = p.add_run(
        "expected = subtotal − discount_amount + shipping_fee\n"
        "valid    = abs(total − expected) < 0.05      # tolerancia $0.05"
    )
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(30, 100, 30)

    doc.add_paragraph()

    # Diagrama RFM
    rfm_buf = create_rfm_diagram()
    doc.add_picture(rfm_buf, width=Inches(5.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Figura 2. Segmentación RFM — dispersión ilustrativa por recencia y frecuencia (tamaño = valor monetario).")

    add_placeholder(doc, "Terminal — [transform] porcentaje de registros válidos")
    add_placeholder(doc, "Terminal — [segment] distribución de segmentos RFM")

    doc.add_page_break()

    # ── 6. ALMACENAMIENTO ─────────────────────────────────────────────────────
    doc.add_heading("6. Etapa 4 — Almacenamiento en Supabase", level=1)
    doc.add_paragraph(
        "Los datos procesados se almacenan en Supabase, plataforma PostgreSQL en la nube. "
        "Se eligió por su facilidad de configuración, soporte RLS (Row Level Security), "
        "API REST integrada y capa gratuita para proyectos académicos."
    )

    doc.add_heading("Esquema de la tabla invoices", level=2)
    schema_tbl = doc.add_table(rows=1, cols=4)
    schema_tbl.style = "Table Grid"
    header_row(schema_tbl, ["Columna", "Tipo", "Constraint", "Descripción"], bg="2E75B6")
    for row in [
        ("row_id", "INTEGER", "PRIMARY KEY", "Número único de factura"),
        ("order_id", "TEXT", "—", "ID del pedido"),
        ("order_date", "DATE", "INDEX", "Fecha del pedido"),
        ("ship_mode", "TEXT", "—", "Modo de envío"),
        ("customer_name", "TEXT", "INDEX", "Nombre del cliente"),
        ("postal_code", "TEXT", "—", "Código postal"),
        ("city / state / country", "TEXT", "—", "Ubicación geográfica"),
        ("product_name", "TEXT", "—", "Nombre del producto"),
        ("sub_category / category", "TEXT", "INDEX", "Clasificación del producto"),
        ("product_id", "TEXT", "—", "SKU del producto"),
        ("quantity", "INTEGER", "—", "Cantidad comprada"),
        ("unit_cost / subtotal", "NUMERIC(12,2)", "—", "Costos individuales"),
        ("discount_pct / amount", "NUMERIC", "—", "Descuentos aplicados"),
        ("shipping_fee / total", "NUMERIC(12,2)", "—", "Envío y total"),
        ("balance_due", "NUMERIC(12,2)", "—", "Saldo pendiente"),
        ("customer_segment", "TEXT", "INDEX", "Segmento RFM: High Value / Loyal / At Risk / New"),
        ("product_theme", "TEXT", "—", "Tema semántico del producto (NLP)"),
        ("source_file", "TEXT", "—", "Nombre del PDF fuente"),
        ("extracted_at", "TIMESTAMPTZ", "DEFAULT now()", "Timestamp de carga"),
    ]:
        add_table_row(schema_tbl, row, font_size=8, mono_cols=[0])

    doc.add_paragraph()
    doc.add_paragraph(
        "La carga trunca la tabla antes de insertar (DELETE sin WHERE), garantizando "
        "un estado limpio y reproducible en cada ejecución. Los datos se insertan en "
        "lotes de 500 registros para optimizar el rendimiento de la API de Supabase."
    )

    add_placeholder(doc, "Supabase — tabla invoices con registros cargados (Table Editor)")
    add_placeholder(doc, "Terminal — [load] Done. X rows inserted into 'invoices'")

    doc.add_page_break()

    # ── 7. VISUALIZACIÓN ──────────────────────────────────────────────────────
    doc.add_heading("7. Etapa 5 — Visualización y dashboard", level=1)
    doc.add_paragraph(
        "El dashboard se conecta directamente a Supabase y permite explorar los datos "
        "procesados desde múltiples perspectivas sin exportaciones manuales."
    )

    doc.add_heading("Vistas del dashboard", level=2)
    for name, desc in [
        ("Resumen general",
         "KPIs: total de facturas, total facturado, descuentos totales, "
         "gasto promedio por pedido."),
        ("Análisis por categoría",
         "Distribución del gasto entre Furniture, Technology y Office Supplies. "
         "Gráficas lollipop y donut por sub-categoría."),
        ("Análisis temporal",
         "Evolución mensual del gasto. Heatmap de actividad. "
         "Identificación de picos y estacionalidad."),
        ("Análisis de clientes",
         "Top clientes por valor total. Gráfica de burbujas RFM. "
         "Filtro interactivo por segmento."),
        ("Temas de producto",
         "Distribución de facturas por product_theme. "
         "Valor promedio por tema semántico."),
        ("Análisis geográfico",
         "Distribución por país y estado."),
    ]:
        p = doc.add_paragraph()
        r = p.add_run(f"▸ {name}: ")
        r.bold = True
        r.font.color.rgb = RGBColor(0x1F, 0x75, 0xB6)
        p.add_run(desc)

    doc.add_paragraph()

    # Diagrama categorías
    cat_buf = create_category_diagram()
    doc.add_picture(cat_buf, width=Inches(6.0))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Figura 3. Ejemplo de distribución de gasto por categoría — lollipop y donut.")

    add_placeholder(doc, "Dashboard — vista resumen general con KPIs")
    add_placeholder(doc, "Dashboard — análisis por categoría")
    add_placeholder(doc, "Dashboard — evolución temporal del gasto")
    add_placeholder(doc, "Dashboard — segmentos RFM de clientes")

    doc.add_page_break()

    # ── 8. ANÁLISIS EJECUTIVO ─────────────────────────────────────────────────
    doc.add_heading("8. Etapa 6 — Análisis ejecutivo", level=1)

    doc.add_paragraph(
        "El proyecto responde a una necesidad común en empresas que reciben facturas, "
        "recibos o comprobantes en formatos distintos y necesitan convertir esa información "
        "dispersa en conocimiento útil para la toma de decisiones. El problema central no es "
        "solo almacenar documentos, sino transformar su contenido en datos confiables, "
        "organizados y comparables para entender en qué se está gastando, quién concentra "
        "el mayor gasto y cómo evoluciona el comportamiento de compra a lo largo del tiempo."
    )
    doc.add_paragraph(
        "A partir del procesamiento de los documentos, la solución permite consolidar información "
        "clave como fechas, proveedores, productos, categorías, valores y moneda en una estructura "
        "homogénea. Esto reduce el trabajo manual, disminuye errores de transcripción y facilita "
        "que la empresa analice sus gastos con mayor rapidez. Además, el uso de inteligencia "
        "artificial aporta valor al clasificar productos en temas y al segmentar clientes con base "
        "en patrones de frecuencia, recencia y valor monetario."
    )

    doc.add_heading("Hallazgos principales", level=2)
    for item in [
        "La información procesada puede concentrarse en una base de datos y en un dashboard, "
        "lo que permite consultar los gastos desde diferentes perspectivas: proveedor, fecha, "
        "categoría, valor total e impuestos.",
        "La segmentación RFM identifica grupos de comportamiento de clientes como High Value, "
        "Loyal, At Risk y New, lo que ayuda a priorizar acciones según el valor y la frecuencia de compra.",
        "La agrupación semántica de productos en 10 temas facilita detectar familias de gasto "
        "recurrentes y comparar categorías similares que antes aparecían dispersas en descripciones distintas.",
        "La validación de los valores calculados en la etapa de transformación mejora la confiabilidad "
        "del análisis, ya que permite detectar registros inconsistentes antes de su uso en el dashboard "
        "o en la base de datos.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("Insights de negocio", level=2)
    for item in [
        "Se puede identificar cuáles proveedores concentran más gasto y cuáles representan compras "
        "más frecuentes, lo que apoya negociaciones, control presupuestal y decisiones de abastecimiento.",
        "La evolución temporal de los gastos permite reconocer picos de consumo, periodos de mayor "
        "actividad y posibles temporadas en las que conviene ajustar presupuesto o inventario.",
        "La clasificación por categorías y temas de producto ayuda a entender en qué tipo de bienes "
        "o servicios se concentra el gasto, facilitando oportunidades de ahorro o consolidación de compras.",
        "La segmentación de clientes permite diferenciar relaciones de alto valor de aquellas que "
        "requieren seguimiento, retención o estrategias de reactivación.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("Valor del tablero", level=2)
    doc.add_paragraph(
        "El dashboard desarrollado traduce el procesamiento técnico en una vista ejecutiva clara. "
        "En lugar de revisar cada documento de forma individual, el usuario puede observar métricas "
        "resumidas y tendencias generales para responder preguntas como: qué proveedor genera más costo, "
        "qué categoría domina el gasto, cómo cambian los importes por periodo y qué clientes aportan "
        "mayor valor al negocio. Esto fortalece la toma de decisiones basada en datos y evita depender "
        "de percepciones aisladas."
    )

    doc.add_heading("Recomendaciones", level=2)
    doc.add_paragraph(
        "Como resultado del análisis, se recomienda usar el sistema para monitorear gastos de forma "
        "periódica, revisar proveedores con mayor concentración de compras y evaluar categorías con "
        "alto impacto presupuestal. También conviene conservar la validación automática de datos para "
        "reducir errores de captura y mantener la calidad de la información que alimenta el tablero."
    )

    doc.add_heading("Reflexión final", level=2)
    doc.add_paragraph(
        "El proyecto demuestra que la inteligencia artificial puede acelerar de manera significativa "
        "la lectura, organización y análisis de facturas, pero su uso debe acompañarse de validación "
        "y supervisión humana. La principal fortaleza de la solución es convertir documentos no "
        "estructurados en información útil para el negocio; su principal limitación es que la calidad "
        "del resultado depende de la calidad y variedad de los documentos fuente. Por ello, el sistema "
        "funciona mejor cuando se usa con controles de calidad, revisión de excepciones y una lógica "
        "clara de interpretación de los resultados."
    )

    doc.add_page_break()

    # ── 9. REFLEXIÓN IA ───────────────────────────────────────────────────────
    doc.add_heading("9. Reflexión sobre el uso de inteligencia artificial", level=1)

    doc.add_heading("Ventajas", level=2)
    for v in [
        "Automatización a escala: procesar cientos de facturas en minutos, tarea que manualmente tomaría días.",
        "Flexibilidad de formato: el LLM se adapta a variaciones de layout que romperían un parser de regex fijo.",
        "Enriquecimiento semántico: NLP agrupa productos similares aunque se describan de forma diferente.",
        "Costo cero en inferencia: Ollama permite usar modelos de 7B parámetros localmente sin APIs de pago.",
        "Trazabilidad: cada registro guarda el método de extracción (IA o regex) y el archivo PDF fuente.",
    ]:
        doc.add_paragraph(v, style="List Bullet")

    doc.add_heading("Limitaciones", level=2)
    for l in [
        "Velocidad en CPU: sin GPU, el modelo 7B tarda ~15-20 segundos por factura. "
        "500 facturas requieren 2-3 horas en hardware estándar.",
        "Alucinaciones (hallucinations): el LLM puede inventar valores para campos ambiguos. "
        "La validación financiera detecta algunos de estos casos.",
        "Dependencia del texto: si pdfplumber no obtiene buen texto (PDF escaneado sin OCR), "
        "la IA no puede compensar la ausencia de información.",
        "Variabilidad leve: aunque temperatura=0, el modelo puede diferir en campos opcionales como sub_category.",
    ]:
        doc.add_paragraph(l, style="List Bullet")

    doc.add_heading("Riesgos", level=2)
    for r in [
        "Privacidad: el texto de las facturas pasa por el modelo. Usar Ollama local elimina este riesgo "
        "al no enviar datos a servicios externos.",
        "Confianza excesiva: los datos generados por IA pueden parecer correctos pero contener errores "
        "sutiles. Siempre se deben validar con reglas de negocio.",
        "Dependencia tecnológica: el pipeline requiere que Ollama esté activo y el modelo descargado. "
        "Una falla del servidor local detiene la extracción IA (el fallback regex sigue operando).",
        "Sesgo del modelo: entrenado principalmente en inglés, puede tener menor precisión en facturas "
        "en otros idiomas.",
    ]:
        doc.add_paragraph(r, style="List Bullet")

    doc.add_page_break()

    # ── 10. CONCLUSIONES ──────────────────────────────────────────────────────
    doc.add_heading("10. Conclusiones", level=1)
    for i, c in enumerate([
        "El pipeline construido demuestra que es posible automatizar la extracción y análisis de "
        "facturas PDF con herramientas de código abierto, sin depender de servicios de pago ni exponer "
        "información sensible a terceros.",
        "La arquitectura AI-first con fallback a regex garantiza robustez: si el LLM falla, el sistema "
        "sigue operando con el método tradicional, asegurando cobertura total del dataset.",
        "La integración de NLP para clasificación semántica y RFM para segmentación de clientes "
        "convierte datos transaccionales simples en inteligencia de negocio accionable.",
        "Supabase demostró ser una solución ágil para almacenamiento en la nube, con soporte para "
        "consultas SQL estándar y acceso desde múltiples herramientas de visualización.",
        "El proyecto es extensible: puede adaptarse a facturas en otros idiomas, incorporar OCR para "
        "PDFs escaneados, agregar más modelos de segmentación o conectarse a otros sistemas de reporting.",
    ], 1):
        p = doc.add_paragraph()
        r = p.add_run(f"{i}. ")
        r.bold = True
        p.add_run(c)

    return doc


# ── Ejecutar ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    out = Path(__file__).parent / "Proyecto_Analitica_Facturas_IA.docx"
    print("Generando documento...")
    doc = build_document()
    doc.save(out)
    print(f"Guardado en: {out}")
